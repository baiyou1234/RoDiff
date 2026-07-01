import os
import pickle
from time import time
from tqdm import tqdm
import torch
import torchvision.utils as vutils
import numpy as np

from networks.unet import UNetModelSwin, AuxNetSwin
import torch.amp as amp
from contextlib import nullcontext
from diffusion.Gaussian_model import create_gaussian_diffusion
import torch.distributed as dist
from copy import deepcopy
from collections import OrderedDict
import h5py
import nibabel as nib
import torch.fft 
import torch.nn.functional as F
import math
from pytorch_wavelets import DWTForward
from piq import vif_p, gmsd, psnr, ssim
from torch.utils.tensorboard import SummaryWriter

nii_path = "/path/to/niigz" # the affine of the reference NIfTI file

img = nib.load(nii_path)

affine_matrix = img.affine

class Model(object):
    def __init__(self, name, device, data_loader, test_data_loader, FLAGS):
        self.name = name
        self.device = device
        self.data_loader = data_loader
        self.test_data_loader = test_data_loader
        self.flags = FLAGS
        self.state = {'epoch': 0, 'step': 0}  
        assert self.name == 'LPET2SPET' 

        num_input_slices = getattr(self.flags, 'num_input_slices', 1)
        self.num_input_slices = num_input_slices
        self.accum_iter = getattr(self.flags, 'accum_iter', 8)

        self.setup_dist()     

        self.build_model()    
        self.create_optim()   

        if self.flags.resume:

            print(f"=> Loaded checkpoint from {self.flags.out_dir}")
            checkpoint_file = os.path.join(self.flags.out_dir, 'content.pth')
            checkpoint = torch.load(checkpoint_file, map_location=self.device)
            self.init_epoch = checkpoint['epoch']

            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.aux_net.load_state_dict(checkpoint['aux_net_state_dict'])
            torch.cuda.empty_cache()

            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("=> loaded checkpoint (epoch {})"
                  .format(checkpoint['epoch']))

            if self.rank == 0 and hasattr(self, 'ema_rate'):
                ema_ckpt_path = os.path.join(self.flags.out_dir, 'ema_model.pth')
                print((f"=> Loaded EMA checkpoint from {str(ema_ckpt_path)}"))
                ema_ckpt = torch.load(ema_ckpt_path, map_location=f"cuda:{self.rank}")
                self._load_ema_state(self.ema_state, ema_ckpt)
            torch.cuda.empty_cache()

            if self.amp_scaler is not None:
                if "amp_scaler" in checkpoint:
                    self.amp_scaler.load_state_dict(checkpoint["amp_scaler"])
                    if self.rank == 0:
                        print("Loading scaler from resumed state...")
        else:
            self.global_step, self.init_epoch = 0, 0


        self.autoencoder = None

        params_diffusion = {
            'sf': self.flags.sf, 
            'schedule_name': self.flags.schedule_name, 
            'schedule_kwargs': self.flags.schedule_kwargs,  
            'etas_end': self.flags.etas_end,  
            'steps': self.flags.steps, 
            'min_noise_level': self.flags.min_noise_level, 
            'kappa': self.flags.kappa,  
            'weighted_mse': self.flags.weighted_mse, 
            'predict_type': self.flags.predict_type,  
            'timestep_respacing': self.flags.timestep_respacing, 
            'scale_factor': self.flags.scale_factor, 
            'normalize_input': self.flags.normalize_input, 
            'latent_flag': self.flags.latent_flag 
        } # parameters of the diffusion model
        self.base_diffusion = create_gaussian_diffusion(**params_diffusion)

        self.dwt_forward = DWTForward(J=1, mode='zero', wave='haar').to(self.device)

        self.writer = SummaryWriter(log_dir=self.flags.out_dir)

        self.best_psnr = -float('inf')


    def _load_ema_state(self, ema_state, ckpt):
        for key in ema_state.keys():
            if key not in ckpt and key.startswith('module'):
                ema_state[key] = deepcopy(ckpt[7:].detach().data)
            elif key not in ckpt and (not key.startswith('module')):
                ema_state[key] = deepcopy(ckpt['module.' + key].detach().data)
            else:
                ema_state[key] = deepcopy(ckpt[key].detach().data)

    def setup_dist(self):
        num_gpus = torch.cuda.device_count()
        self.num_gpus = num_gpus
        self.rank = 0


    def build_model(self):
        aux_net = AuxNetSwin(
            image_size = self.flags.image_size,
            in_channels = 2 * self.num_input_slices,      
            model_channels = self.flags.model_channels,
            out_channels = 2 * self.num_input_slices,     
            num_res_blocks = self.flags.num_res_blocks,
            attention_resolutions = self.flags.attention_resolutions, 
            channel_mult=(1, 2, 4, 8)
        ).to(self.device) 
        
        model = UNetModelSwin(image_size = self.flags.image_size, in_channels = self.flags.in_channels, model_channels = self.flags.model_channels, 
                              out_channels = self.flags.out_channels, num_res_blocks = self.flags.num_res_blocks, 
                              attention_resolutions = self.flags.attention_resolutions, lq_size=self.flags.image_size,
                              ).to(self.device)

        self.model = model
        self.aux_net = aux_net

        if self.rank == 0 and self.flags.ema_rate is not None:
            self.ema_model = deepcopy(model).to(self.device) 
            self.ema_state = OrderedDict(
                {key:deepcopy(value.data).float() for key, value in self.model.state_dict().items()}
                )
            self.ema_ignore_keys = [x for x in self.ema_state.keys() if ('running_' in x or 'num_batches_tracked' in x)]
        else:
            print("EMA is not used, as ema_rate is not defined.")

        # model information
        self.print_model_info()

    def print_model_info(self):
        if self.rank == 0:

            num_params = 0
            for param in self.model.parameters():
                num_params += param.numel()

            num_params = num_params / 1000**2
            print(f"Number of parameters: {num_params:.2f}M")


    def create_optim(self):
        all_params = list(self.model.parameters()) + list(self.aux_net.parameters())
        self.optimizer = torch.optim.RAdam(all_params, lr=self.flags.lr, betas=self.flags.betas_G, weight_decay=self.flags.weight_decay)
        # amp settings
        self.amp_scaler = amp.GradScaler('cuda') if self.flags.use_amp else None

    def train(self, epochs):
        print(f"Number of total steps {len(self.data_loader) * self.flags.batch_size}")

        total_loss = {}
        total_loss['mse'] = []
        total_loss['fft'] = []
        total_loss['dwt'] = []
        total_loss['aux'] = [] 

        total_loss['mse_sample'] = []
        total_loss['dwt_sample'] = []
        total_loss['fft_sample'] = []
        total_loss['aux_sample'] = [] 
        total_loss['train_time'] = []
        total_loss['valid_time'] = []
        

        best_loss = None
        s_time_all = time()
        for epoch in range(self.init_epoch, epochs):
            # loss_mse_running, loss_fft_running, loss_dwt_running, loss_aux_running = 0., 0., 0., 0.

            loss_mse_running = torch.tensor(0., device=self.device)
            loss_fft_running = torch.tensor(0., device=self.device)
            loss_dwt_running = torch.tensor(0., device=self.device)
            loss_aux_running = torch.tensor(0., device=self.device)
            
            self.current_epoch = epoch  + 1
            self.model.train()
            loop = tqdm(self.data_loader, ascii=True, desc=f'Epoch [{epoch + 1}/{epochs}]')
            s_time_epoch = time()
            for _jj, data in enumerate(loop):
                s_time = time()
                hq = data['hq'].to(self.device, dtype=torch.float)
                lq = data['lq'].to(self.device, dtype=torch.float)

                center_idx = self.num_input_slices
                lq_center = lq[:, center_idx:center_idx+1, :, :]
                hq_center = hq[:, center_idx:center_idx+1, :, :]

                tt = torch.randint(
                    0, self.flags.steps,
                    size=(self.flags.batch_size,),
                    device=self.device,
                )

                aux_in = torch.cat((lq[:, :center_idx, :, :], lq[:, center_idx+1:, :, :]), dim=1)
                aux_target = torch.cat((hq[:, :center_idx, :, :], hq[:, center_idx+1:, :, :]), dim=1)

                aux_features, aux_loss = self.aux_net(aux_in, target=aux_target)
                if self.flags.cond_lq:
                    model_kwargs = {'lq': lq_center, 'aux_features': aux_features}
                else:
                    model_kwargs = None

                noise = torch.randn(
                    size=hq_center.shape,
                    device=self.device,
                )

                compute_losses = self.base_diffusion.training_losses(
                    model=self.model,
                    x_start=hq_center,
                    y=lq_center,
                    t=tt,
                    first_stage_model=self.autoencoder,
                    model_kwargs=model_kwargs,
                    noise=noise,
                )
                if self.num_gpus > 1 and (_jj + 1) % self.accum_iter != 0:
                    with self.model.no_sync():
                        losses, z0_pred, z_t = self.backward_step(compute_losses, hq_center, aux_loss=aux_loss)
                else:
                    losses, z0_pred, z_t = self.backward_step(compute_losses, hq_center, aux_loss=aux_loss)

                # if self.flags.num_gpus <= 1:
                #     losses, z0_pred, z_t = self.backward_step(compute_losses, hq, aux_loss=aux_loss)
                # else:
                #     with self.model.no_sync():
                #         losses, z0_pred, z_t = self.backward_step(compute_losses, hq, aux_loss=aux_loss)

                if (_jj + 1) % self.accum_iter == 0:
                    if self.flags.use_amp:
                        self.amp_scaler.step(self.optimizer)
                        self.amp_scaler.update()
                    else:
                        # torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        self.optimizer.step()

                    self.model.zero_grad()
                    self.update_ema_model()

                # with torch.no_grad():
                #     loop.set_postfix(
                #                     mse = float(losses['mse'].mean()),
                #                     fft_loss = float(losses['fft_loss'].mean()),
                #                     dwt_hh_loss = float(losses['dwt_hh_loss'].mean()),
                #                     aux_loss = float(losses['aux_loss'].mean()) 
                #                      )
                #     loss_mse_running += float(losses['mse'].mean())
                #     loss_fft_running += float(losses['fft_loss'].mean())
                #     loss_dwt_running += float(losses['dwt_hh_loss'].mean())
                #     loss_aux_running += float(losses['aux_loss'].mean())

                #     total_loss['mse_sample'].append(float(losses['mse'].mean()))
                #     total_loss['fft_sample'].append(float(losses['fft_loss'].mean()))
                #     total_loss['dwt_sample'].append(float(losses['dwt_hh_loss'].mean()))
                #     total_loss['aux_sample'].append(float(losses['aux_loss'].mean()))
                #     total_loss['train_time'].append(float(time() - s_time))

                #     global_step = epoch * len(self.data_loader) + _jj

                #     self.writer.add_scalar("train/mse", losses['mse'].mean().item(), global_step)
                #     self.writer.add_scalar("train/fft", losses['fft_loss'].mean().item(), global_step)
                #     self.writer.add_scalar("train/dwt", losses['dwt_hh_loss'].mean().item(), global_step)
                #     self.writer.add_scalar("train/aux", losses['aux_loss'].mean().item(), global_step)
                with torch.no_grad():
                    loss_mse_running += losses['mse'].mean().detach()
                    loss_fft_running += losses['fft_loss'].mean().detach()
                    loss_dwt_running += losses['dwt_hh_loss'].mean().detach()
                    loss_aux_running += losses['aux_loss'].mean().detach()
                    
                    global_step = epoch * len(self.data_loader) + _jj
                    
                    log_interval = 50 
                    
                    if global_step % log_interval == 0:
                        val_mse = losses['mse'].mean().item()
                        val_fft = losses['fft_loss'].mean().item()
                        val_dwt = losses['dwt_hh_loss'].mean().item()
                        val_aux = losses['aux_loss'].mean().item()
                        val_total = losses['loss'].mean().item()

                        loop.set_postfix(
                            mse=val_mse,
                            fft=val_fft,
                            dwt=val_dwt,
                            aux=val_aux
                        )

                        self.writer.add_scalar("train/mse", val_mse, global_step)
                        self.writer.add_scalar("train/fft", val_fft, global_step)
                        self.writer.add_scalar("train/dwt", val_dwt, global_step)
                        self.writer.add_scalar("train/aux", val_aux, global_step)
                        self.writer.add_scalar("train/total", val_total, global_step)

                        total_loss['mse_sample'].append(val_mse)
                        total_loss['fft_sample'].append(val_fft)
                        total_loss['dwt_sample'].append(val_dwt)
                        total_loss['aux_sample'].append(val_aux)
                        total_loss['train_time'].append(float(time() - s_time))


            # print(
            #     f"\nMSE: {loss_mse_running / len(self.data_loader):.6f}, "
            #     f"\nFFT_Loss: {loss_fft_running / len(self.data_loader):.6f}, "
            #     f"\nDWT_Loss: {loss_dwt_running / len(self.data_loader):.6f}, "
            #     f"\nAux_Loss: {loss_aux_running / len(self.data_loader):.6f} "
            # )

            # with torch.no_grad():
            #     total_loss['mse'].append(loss_mse_running / len(self.data_loader))
            #     total_loss['fft'].append(loss_fft_running / len(self.data_loader))
            #     total_loss['dwt'].append(loss_dwt_running / len(self.data_loader))
            #     total_loss['aux'].append(loss_aux_running / len(self.data_loader))

            print(f"Epoch {epoch + 1} completed in {(time() - s_time_epoch) / 60:.2f} (min)")

            val_interval = 5
            
            if (epoch + 1) % val_interval == 0 or (epoch + 1) in [1, epochs]:
                # validation phase
                self.validation(batch_idx=epoch)

            self.save_to(path=self.flags.out_dir, name=self.flags.model_name)

        print(f"{total_loss['mse'] = }")
        print(f"{total_loss['fft'] = }")
        print(f"{total_loss['dwt'] = }")
        print(f"{total_loss['aux'] = }")

        with open(os.path.join(self.flags.out_dir, f'metrics_all.pkl'), 'wb') as file_all:
            # Save the dictionary to the file
            pickle.dump(total_loss, file_all)

        total_time = time() - s_time_all
        print('Total train time: {:.2f} (hrs)'.format(total_time / 3600.))

    @torch.no_grad()
    def update_ema_model(self):
        if self.flags.num_gpus > 1:
            dist.barrier()
        if self.rank == 0:
            source_state = self.model.state_dict()
            rate = self.flags.ema_rate
            for key, value in self.ema_state.items():
                if key in self.ema_ignore_keys:
                    self.ema_state[key] = source_state[key]
                else:
                    self.ema_state[key].mul_(rate).add_(source_state[key].detach().data, alpha=1 - rate)

    def backward_step(self, dif_loss_wrapper, target_data, aux_loss=None):
        loss_coef = self.flags.loss_coef 
        
        lambda_mse = loss_coef[0]
        lambda_fft = loss_coef[1]
        lambda_dwt = loss_coef[2]
        lambda_aux = loss_coef[3]

        context = torch.amp.autocast('cuda') if self.flags.use_amp else nullcontext()
        
        with context:
            losses, z_t, z0_pred = dif_loss_wrapper
            x0_pred = z0_pred
            
            x0_pred_clamped = x0_pred.clamp(-1.0, 1.0)
            target = target_data

            fft_pred = torch.fft.rfft2(x0_pred_clamped, dim=(-2, -1), norm='ortho')
            fft_target = torch.fft.rfft2(target, dim=(-2, -1), norm='ortho')
            losses['fft_loss'] = F.mse_loss(torch.abs(fft_pred), torch.abs(fft_target))

            # with torch.cuda.amp.autocast(enabled=False):
            #     # 确保输入是 float32
            #     pred_fp32 = x0_pred_clamped.float()
            #     target_fp32 = target.float()
                
            #     # 计算 Focal Frequency Loss
            #     losses['fft_loss'] = self.focal_freq_loss(pred_fp32, target_fp32)

            yl_pred, yh_pred = self.dwt_forward(x0_pred_clamped)
            hh_pred = yh_pred[0][:, :, 2, :, :] 
            with torch.no_grad():
                yl_target, yh_target = self.dwt_forward(target)
                hh_target = yh_target[0][:, :, 2, :, :] 

            losses['dwt_hh_loss'] = F.mse_loss(hh_pred, hh_target)

            losses["mse"] *= lambda_mse
            
            losses["loss"] = losses["mse"] + (lambda_fft * losses['fft_loss']) + (lambda_dwt * losses['dwt_hh_loss'])

            if aux_loss is not None:
                losses['aux_loss'] = aux_loss
                losses["loss"] += lambda_aux * losses['aux_loss']

            loss = losses['loss'].mean() / self.accum_iter

        if self.amp_scaler is None:
            loss.backward()
        else:
            self.amp_scaler.scale(loss).backward()

        return losses, x0_pred, z_t
    
    def validation(self, batch_idx):
        if self.rank == 0: 
            print(f"Performing validation at Epoch {self.current_epoch} ...")
            
            self.model.eval()
            self.aux_net.eval()

            volume_buffer = {}
            avg_metrics = {'psnr': [], 'ssim': [], 'nmse': []}

            with torch.no_grad():
                for data in tqdm(self.test_data_loader, desc="Validating", leave=False):
                    lq = data['lq'].to(self.device, dtype=torch.float)
                    hq = data['hq'].to(self.device, dtype=torch.float)
                    filenames = data['file_name']

                    center_idx = self.num_input_slices
                    lq_center = lq[:, center_idx:center_idx+1, :, :]
                    hq_center = hq[:, center_idx:center_idx+1, :, :]

                    aux_in = torch.cat((lq[:, :center_idx, :, :], lq[:, center_idx+1:, :, :]), dim=1)

                    aux_features, _ = self.aux_net(aux_in, target=None)

                    if self.flags.cond_lq:
                        model_kwargs = {'lq': lq_center, 'aux_features': aux_features}
                    else:
                        model_kwargs = None
                    
                    sample = self.base_diffusion.p_sample_loop(
                        y=lq_center,
                        model=self.model,
                        first_stage_model=self.autoencoder,
                        noise=None,
                        noise_repeat=False,
                        clip_denoised=True,
                        denoised_fn=None,
                        model_kwargs=model_kwargs,
                        progress=False
                    )

                    if self.flags.image_size == 128:
                        pred_cpu = sample.detach().cpu()
                        hq_cpu = hq_center.detach().cpu()
                    else:
                        pred_cpu = sample[..., 4:-4, 4:-4].detach().cpu()
                        hq_cpu = hq_center[..., 4:-4, 4:-4].detach().cpu()

                    for b in range(len(filenames)):
                        fname = filenames[b]
                        if fname not in volume_buffer:
                            volume_buffer[fname] = {'pred': [], 'gt': []}
                        
                        volume_buffer[fname]['pred'].append(pred_cpu[b])
                        volume_buffer[fname]['gt'].append(hq_cpu[b])

            print("Calculating Validation Metrics...")
            for fname, vdata in volume_buffer.items():
                vol_pred_tensor = torch.stack(vdata['pred'], dim=0)
                vol_gt_tensor   = torch.stack(vdata['gt'], dim=0)

                vol_pred_tensor = torch.clamp(vol_pred_tensor, -1, 1) * 0.5 + 0.5
                vol_gt_tensor   = torch.clamp(vol_gt_tensor, -1, 1) * 0.5 + 0.5

                c_psnr = psnr(vol_pred_tensor, vol_gt_tensor, data_range=1.0).item()
                c_ssim = ssim(vol_pred_tensor, vol_gt_tensor, data_range=1.0).item()
                
                diff = vol_gt_tensor - vol_pred_tensor
                c_nmse = (torch.norm(diff) ** 2 / torch.norm(vol_gt_tensor) ** 2).item()

                avg_metrics['psnr'].append(c_psnr)
                avg_metrics['ssim'].append(c_ssim)
                avg_metrics['nmse'].append(c_nmse)

            mean_psnr = np.mean(avg_metrics['psnr'])
            mean_ssim = np.mean(avg_metrics['ssim'])
            mean_nmse = np.mean(avg_metrics['nmse'])

            print(f"Val Epoch {self.current_epoch} Results: PSNR: {mean_psnr:.4f}, SSIM: {mean_ssim:.4f}, NMSE: {mean_nmse:.4f}")

            if mean_psnr > self.best_psnr:
                self.best_psnr = mean_psnr
                print(f"New best PSNR: {self.best_psnr:.4f}. Saving best model...")
                self.save_to(path=self.flags.out_dir, name='best_model')

            self.model.train()

    @staticmethod
    def minimax_4d(X, min_value=0, max_value=1.0):
        _max_value = torch.amax(X, dim=(2, 3), keepdim=True)
        _min_value = torch.amin(X, dim=(2, 3), keepdim=True)

        X_std = (X - _min_value) / (_max_value - _min_value)
        return X_std * (max_value - min_value) + min_value
    
    def inference_(self, batch_size=None, out_dir=None):
        if batch_size is None:
            batch_size = self.flags.test_batch_size
        
        if out_dir is None:
            out_dir = self.flags.out_dir_test
        os.makedirs(out_dir, exist_ok=True)

        print(f"Start Inference. Total steps: {len(self.test_data_loader) * batch_size}")
        print("Saving results to:", out_dir)

        self.model.eval()
        self.aux_net.eval()

        volume_buffer = {}
        
        avg_metrics = {'psnr': [], 'ssim': [], 'nmse': []}
        
        patient_metrics = []

        with torch.no_grad():
            for i, data in enumerate(tqdm(self.test_data_loader, desc="Inferencing")):
                lq = data['lq'].to(self.device, dtype=torch.float) # [B, 5, H+8, W+8]
                hq = data['hq'].to(self.device, dtype=torch.float) 
                filenames = data['file_name']  # tuple of filenames in this batch

                center_idx = self.num_input_slices
                lq_center = lq[:, center_idx:center_idx+1, :, :]
                hq_center = hq[:, center_idx:center_idx+1, :, :]

                aux_in = torch.cat((lq[:, :center_idx, :, :], lq[:, center_idx+1:, :, :]), dim=1)

                aux_features, _ = self.aux_net(aux_in, target=None)
                
                model_kwargs = {'lq': lq_center, 'aux_features': aux_features} if self.flags.cond_lq else None

                target_shape = (lq.shape[0], self.flags.out_channels, lq.shape[2], lq.shape[3])

                sample = self.base_diffusion.p_sample_loop(
                    y=lq_center,
                    model=self.model,
                    first_stage_model=self.autoencoder,
                    noise=None,
                    noise_repeat=False,
                    clip_denoised=True,
                    denoised_fn=None,
                    model_kwargs=model_kwargs,
                    progress=False
                )

                if self.flags.image_size == 128:
                    pred_cpu = sample.detach().cpu()
                    hq_cpu = hq_center.detach().cpu()
                    lq_cpu = lq.detach().cpu()
                else:
                    pred_cpu = sample[..., 4:-4, 4:-4].detach().cpu()
                    hq_cpu = hq_center[..., 4:-4, 4:-4].detach().cpu()
                    lq_cpu = lq[..., 4:-4, 4:-4].detach().cpu()
                
                for b in range(len(filenames)):
                    fname = filenames[b]
                    
                    if fname not in volume_buffer:
                        volume_buffer[fname] = {'pred': [], 'gt': [], 'lq': []}
                    
                    volume_buffer[fname]['pred'].append(pred_cpu[b])
                    volume_buffer[fname]['gt'].append(hq_cpu[b])
                    volume_buffer[fname]['lq'].append(lq_cpu[b])

        print("\nReconstructing 3D Volumes and Calculating Metrics...")
        
        for fname, vdata in tqdm(volume_buffer.items(), desc="Saving Volumes"):
            vol_pred_tensor = torch.stack(vdata['pred'], dim=0) # [D, 1, H, W]
            vol_gt_tensor   = torch.stack(vdata['gt'], dim=0)   # [D, 1, H, W]

            vol_pred_tensor = torch.clamp(vol_pred_tensor, -1, 1) * 0.5 + 0.5
            vol_gt_tensor   = torch.clamp(vol_gt_tensor, -1, 1) * 0.5 + 0.5

            c_psnr = psnr(vol_pred_tensor, vol_gt_tensor, data_range=1.0).item()
            c_ssim = ssim(vol_pred_tensor, vol_gt_tensor, data_range=1.0).item()

            diff = vol_gt_tensor - vol_pred_tensor
            c_nmse = (torch.norm(diff) ** 2 / torch.norm(vol_gt_tensor) ** 2).item()

            avg_metrics['psnr'].append(c_psnr)
            avg_metrics['ssim'].append(c_ssim)
            avg_metrics['nmse'].append(c_nmse)
            
            patient_metrics.append({'name': fname, 'psnr': c_psnr, 'ssim': c_ssim, 'nmse': c_nmse})

            affine = affine_matrix
            
            vol_pred_np = vol_pred_tensor.squeeze(1).permute(1, 2, 0).numpy()
            vol_gt_np = vol_gt_tensor.squeeze(1).permute(1, 2, 0).numpy()
            
            save_img = nib.Nifti1Image(vol_pred_np, affine)
            nib.save(save_img, os.path.join(out_dir, f"{fname}_Pred.nii.gz"))
            
            nib.save(nib.Nifti1Image(vol_gt_np, affine), os.path.join(out_dir, f"{fname}_GT.nii.gz"))

        print("\n" + "="*40)
        print("Final Test Results (Average over patients):")
        print(f"PSNR: {np.mean(avg_metrics['psnr']):.4f} +/- {np.std(avg_metrics['psnr']):.4f}")
        print(f"SSIM: {np.mean(avg_metrics['ssim']):.4f} +/- {np.std(avg_metrics['ssim']):.4f}")
        print(f"NMSE: {np.mean(avg_metrics['nmse']):.4f} +/- {np.std(avg_metrics['nmse']):.4f}")
        print("="*40)
        
        import pandas as pd
        df = pd.DataFrame(patient_metrics)
        df.to_csv(os.path.join(out_dir, 'metrics_summary.csv'), index=False)


    # Compute NMSE (custom implementation)
    def compute_nmse(self, dist, ref):
        # NMSE = ||ref - dist||^2 / ||ref||^2
        return torch.sum((ref - dist) ** 2) / torch.sum(ref ** 2)
    def to_int(self, x):
        x = x.clip(-1, 1).detach().cpu().numpy() * 0.5 + 0.5
        x = x * 255.0
        return x.round().astype(np.uint8)
    def load_model_inference(self,
                  path='',
                  name=None,
                  verbose=True):
        if name is None:
            name = 'content.pth'
        if verbose:
            print('\nLoading models and checkpoint from {} ...'.format(name))

        print(f"=> Loaded checkpoint from {path}")
        checkpoint_file = os.path.join(path, name)
        checkpoint = torch.load(checkpoint_file, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.aux_net.load_state_dict(checkpoint['aux_net_state_dict'])
        torch.cuda.empty_cache()



    def save_to(self,
                path='',
                name=None,
                verbose=True):
        content = {'epoch': self.current_epoch,
                   'args': self.flags,
                   'model_state_dict': self.model.state_dict(),
                   'aux_net_state_dict': self.aux_net.state_dict(),
                   'optimizer_state_dict': self.optimizer.state_dict(),
                   }

        if name is None:
            name = self.name

        if verbose:
            print('\nSaving models {} ...'.format(name))
        torch.save(self.model.state_dict(), os.path.join(path, '{}.pt'.format(name)))
        
        if self.amp_scaler is not None:
            content['amp_scaler'] = self.amp_scaler.state_dict()

        torch.save(content, os.path.join(path, 'content.pth'))

        torch.save(self.ema_state, os.path.join(path, 'ema_model.pth'))


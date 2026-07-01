import torch
from torch.utils.data import Dataset
import os
import numpy as np
import nibabel as nib
from natsort import natsorted
from tqdm import tqdm
import torch.nn.functional as F

class PETDataset2D(Dataset):
    def __init__(self, lpet_dir: str, spet_dir: str, to_test: bool = False, num_input_slices: int = 1):
        self.lpet_dir = lpet_dir
        self.spet_dir = spet_dir
        self.num_input_slices = num_input_slices
        
        if to_test:
            lpet_files = natsorted(os.listdir(lpet_dir))
        else:
            lpet_files = os.listdir(lpet_dir)
        
        file_pairs = []
        for lpet_file in lpet_files:
            if not lpet_file.endswith('.nii.gz'):
                continue
            spet_file = lpet_file.replace('_LPET', '_SPET')
            lpet_path = os.path.join(lpet_dir, lpet_file)
            spet_path = os.path.join(spet_dir, spet_file)
            
            if os.path.exists(spet_path):
                file_pairs.append((lpet_path, spet_path))
            else:
                print(f"Path not exists {spet_path}")
        
        self.lpet_volumes = []
        self.spet_volumes = []
        self.slice_indices = []
        self.vol_names = []
        
        print(f"Loading {len(file_pairs)} volumes")
        
        pad_args = (0, 0, 4, 4, 4, 4)

        for vol_idx, (lpet_path, spet_path) in enumerate(tqdm(file_pairs, desc="Loading...")):
            file_name = os.path.basename(lpet_path)
            basename = file_name.split('_LPET')[0]
            self.vol_names.append(basename)

            lpet_data = nib.load(lpet_path).get_fdata(dtype=np.float32)
            spet_data = nib.load(spet_path).get_fdata(dtype=np.float32)
            
            lpet_tensor = torch.from_numpy(lpet_data)
            spet_tensor = torch.from_numpy(spet_data)

            lpet_tensor = self.miniMax(lpet_tensor)
            spet_tensor = self.miniMax(spet_tensor)

            lpet_tensor = F.pad(lpet_tensor, pad_args, mode='constant', value=-1.0)
            spet_tensor = F.pad(spet_tensor, pad_args, mode='constant', value=-1.0)

            self.lpet_volumes.append(lpet_tensor)
            self.spet_volumes.append(spet_tensor)
            
            num_slices = lpet_data.shape[2]
            for slice_idx in range(num_slices):
                self.slice_indices.append((vol_idx, slice_idx))
        
        print(f"{len(self.vol_names)} volumes, {len(self.slice_indices)} slices")
        
        mem_usage = sum(v.numel() * 4 for v in self.lpet_volumes) + \
                    sum(v.numel() * 4 for v in self.spet_volumes)
        print(f"Mem_usage: {mem_usage / 1024**3:.2f} GB")
    
    def __len__(self):
        return len(self.slice_indices)
    
    @staticmethod
    def miniMax(X, max_value=1., min_value=-1.0):
        X = X.cpu().numpy().astype(np.float32)
        X_min = X.min()
        X_max = np.quantile(X, 0.99)
        
        if X_max - X_min < 1e-8:
            return torch.zeros_like(X) + min_value
            
        X_std = (X - X_min) / (X_max - X_min)
        X_std = np.clip(X_std, 0, 1)
        X_std = X_std * (max_value - min_value) + min_value
        return torch.from_numpy(X_std)
    
    def __getitem__(self, idx):
        vol_idx, slice_idx = self.slice_indices[idx]

        lpet_vol = self.lpet_volumes[vol_idx]
        spet_vol = self.spet_volumes[vol_idx]
        
        depth = lpet_vol.shape[2]

        indices = []
        for i in range(-self.num_input_slices, self.num_input_slices + 1):
            neighbor_idx = slice_idx + i
            neighbor_idx = max(0, min(depth - 1, neighbor_idx))
            indices.append(neighbor_idx)
        
        img_lr_stack = lpet_vol[:, :, indices]

        img_lr = img_lr_stack.permute(2, 0, 1)

        img_hr_stack = spet_vol[:, :, indices] 
        
        img_hr = img_hr_stack.permute(2, 0, 1)
        
        return {
            'hq': img_hr, #[C, H, W]
            'lq': img_lr, #[C, H, W]
            'file_name': self.vol_names[vol_idx],
            'slice_id': slice_idx,
        }

class PETDataset2D_(Dataset):
    def __init__(self, lpet_dir: str, spet_dir: str, to_test: bool = False, num_input_slices: int = 1):
        self.lpet_dir = lpet_dir
        self.spet_dir = spet_dir
        self.num_input_slices = num_input_slices
        
        if to_test:
            lpet_files = natsorted(os.listdir(lpet_dir))
        else:
            lpet_files = os.listdir(lpet_dir)
        
        file_pairs = []
        for lpet_file in lpet_files:
            if not lpet_file.endswith('.nii.gz'):
                continue
            spet_file = lpet_file.replace('_LPET', '_SPET')
            lpet_path = os.path.join(lpet_dir, lpet_file)
            spet_path = os.path.join(spet_dir, spet_file)
            
            if os.path.exists(spet_path):
                file_pairs.append((lpet_path, spet_path))
            else:
                print(f"Path not exists {spet_path}")
        
        self.lpet_volumes = []
        self.spet_volumes = []
        self.slice_indices = []
        self.vol_names = []
        
        print(f"Loading {len(file_pairs)} volumes")

        for vol_idx, (lpet_path, spet_path) in enumerate(tqdm(file_pairs, desc="Loading...")):
            file_name = os.path.basename(lpet_path)
            basename = file_name.split('_LPET')[0]
            self.vol_names.append(basename)

            lpet_data = nib.load(lpet_path).get_fdata(dtype=np.float32)
            spet_data = nib.load(spet_path).get_fdata(dtype=np.float32)
        
            lpet_tensor = torch.from_numpy(lpet_data)
            spet_tensor = torch.from_numpy(spet_data)

            lpet_tensor = self.miniMax(lpet_tensor)
            spet_tensor = self.miniMax(spet_tensor)
            
            self.lpet_volumes.append(lpet_tensor)
            self.spet_volumes.append(spet_tensor)
            
            num_slices = lpet_data.shape[2]
            for slice_idx in range(num_slices):
                self.slice_indices.append((vol_idx, slice_idx))
        
        print(f"{len(self.vol_names)} volumes, {len(self.slice_indices)} slices")
        
        mem_usage = sum(v.numel() * 4 for v in self.lpet_volumes) + \
                    sum(v.numel() * 4 for v in self.spet_volumes)
        print(f"mem_usage: {mem_usage / 1024**3:.2f} GB")
    
    def __len__(self):
        return len(self.slice_indices)
    
    @staticmethod
    def miniMax(X, max_value=1., min_value=-1.0):
        X = X.cpu().numpy().astype(np.float32)
        X_min = X.min()
        X_max = np.quantile(X, 0.99)
        
        if X_max - X_min < 1e-8:
            return torch.zeros_like(X) + min_value
            
        X_std = (X - X_min) / (X_max - X_min)
        X_std = np.clip(X_std, 0, 1)
        X_std = X_std * (max_value - min_value) + min_value
        return torch.from_numpy(X_std)
    
    def __getitem__(self, idx):
        vol_idx, slice_idx = self.slice_indices[idx]

        lpet_vol = self.lpet_volumes[vol_idx]
        spet_vol = self.spet_volumes[vol_idx]
        
        depth = lpet_vol.shape[2]

        indices = []
        for i in range(-self.num_input_slices, self.num_input_slices + 1):
            neighbor_idx = slice_idx + i
            neighbor_idx = max(0, min(depth - 1, neighbor_idx))
            indices.append(neighbor_idx)
        
        img_lr_stack = lpet_vol[:, :, indices]

        img_lr = img_lr_stack.permute(2, 0, 1)

        img_hr_stack = spet_vol[:, :, indices] 
        
        img_hr = img_hr_stack.permute(2, 0, 1)
        
        return {
            'hq': img_hr, #[C, H, W]
            'lq': img_lr, #[C, H, W]
            'file_name': self.vol_names[vol_idx],
            'slice_id': slice_idx,
        }
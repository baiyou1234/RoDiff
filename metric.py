import os
import numpy as np
import nibabel as nib
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import normalized_root_mse as nmse
from skimage.metrics import structural_similarity as ssim
import pandas as pd  

def load_nii(path):
    """Load .nii.gz file as numpy array"""
    img = nib.load(path)
    return img.get_fdata().astype(np.float32)

def check_and_minmax_norm(img):
    img = img.astype(np.float32)
    max_val = np.max(img)
    
    if max_val > 1:
        min_val = np.min(img)
        if max_val - min_val != 0:
            img = (img - min_val) / (max_val - min_val)
        else:
            img = np.zeros_like(img)
    return img

def normalize_robust(img):
    img = img.astype(np.float32)

    val_min = np.min(img)
    val_99 = np.percentile(img, 99) 
    
    if val_99 - val_min == 0:
        return np.zeros_like(img)
    
    img_norm = (img - val_min) / (val_99 - val_min)

    img_norm = np.clip(img_norm, 0, 1)
    
    return img_norm

def calculate_ncc(img1, img2):
    img1 = np.asarray(img1)
    img2 = np.asarray(img2)
    
    flat_img1 = img1.ravel()
    flat_img2 = img2.ravel()

    img1_mean = flat_img1.mean()
    img2_mean = flat_img2.mean()
    
    img1_centered = flat_img1 - img1_mean
    img2_centered = flat_img2 - img2_mean
    
    numerator = np.sum(img1_centered * img2_centered)
    
    denominator = np.sqrt(np.sum(img1_centered**2) * np.sum(img2_centered**2))
    
    if denominator == 0:
        return 0.0
    
    ncc = numerator / denominator
    return ncc

if __name__ == "__main__":
    lpet_dir = r"/path/to/lpet" 
    spet_dir = r"/path/to/spet" 

    lpet_files = sorted([os.path.join(lpet_dir, f) for f in os.listdir(lpet_dir) if f.endswith("d.nii.gz")])
    spet_files = sorted([os.path.join(spet_dir, f) for f in os.listdir(spet_dir) if f.endswith(".nii.gz")])

    if len(lpet_files) != len(spet_files):
        print("Len error")
    
    print("Found {} LPET files and {} SPET files".format(len(lpet_files), len(spet_files)))

    total_psnr = []
    total_ssim = []
    total_nmse = []
    total_ncc  = [] 

    detailed_results = []

    for i in range(len(lpet_files)):
        print("-" * 50)
        print("Processing: \n  LPET: {}\n  SPET: {}".format(lpet_files[i], spet_files[i]))

        try:
            SPETimg = load_nii(spet_files[i])  
            SPETimg = normalize_robust(SPETimg) 

            LPETimg = load_nii(lpet_files[i])  
            LPETimg = np.clip(LPETimg, 0, 1)
        except Exception as e:
            print(f"Error loading: {e}.")
            continue

        if SPETimg.shape != LPETimg.shape:
            print(SPETimg.shape, LPETimg.shape)
            print("Shape error")
            continue

        mask = SPETimg <= 0.05
        SPETimg_masked = SPETimg.copy()
        LPETimg_masked = LPETimg.copy()
        SPETimg_masked[mask] = 0
        LPETimg_masked[mask] = 0

        y = np.nonzero(SPETimg_masked)
        im1_1 = LPETimg_masked[y] 
        im2_1 = SPETimg_masked[y] 

        dr = np.max([im1_1.max(), im2_1.max()]) - np.min([im1_1.min(), im2_1.min()])
        if dr == 0:
            print("Warning: The data range is zero, PSNR cannot be calculated.")
            cur_psnr = 0.0
        else:
            cur_psnr = psnr(im1_1, im2_1, data_range=dr)

        cur_ssim = ssim(LPETimg_masked, SPETimg_masked, 
                        data_range=SPETimg_masked.max() - SPETimg_masked.min(), 
                        channel_axis=None) 

        cur_nmse = nmse(im1_1, im2_1) ** 2

        cur_ncc = calculate_ncc(im1_1, im2_1)

        print("PSNR: {:.6f}  SSIM: {:.6f}  NMSE: {:.6f}  NCC: {:.6f}".format(cur_psnr, cur_ssim, cur_nmse, cur_ncc))

        total_psnr.append(cur_psnr)
        total_ssim.append(cur_ssim)
        total_nmse.append(cur_nmse)
        total_ncc.append(cur_ncc) 

        fname = os.path.basename(lpet_files[i])
        detailed_results.append({
            "Filename": fname,
            "PSNR": cur_psnr,
            "SSIM": cur_ssim,
            "NMSE": cur_nmse,
            "NCC": cur_ncc
        })

    if not total_psnr:
        print("\nError")
    else:
        avg_psnr = np.mean(total_psnr)
        std_psnr = np.std(total_psnr)
        
        avg_ssim = np.mean(total_ssim)
        std_ssim = np.std(total_ssim)
        
        avg_nmse = np.mean(total_nmse)
        std_nmse = np.std(total_nmse)
        
        avg_ncc = np.mean(total_ncc)
        std_ncc = np.std(total_ncc)

        print("\n" + "=" * 50)
        
        print("\n**PSNR (Peak Signal-to-Noise Ratio)**")
        print("  Avg. PSNR: {:.6f}".format(avg_psnr))
        print("  Std. PSNR: {:.6f}".format(std_psnr))
        
        print("\n**SSIM (Structural Similarity Index)**")
        print("  Avg. SSIM: {:.6f}".format(avg_ssim))
        print("  Std. SSIM: {:.6f}".format(std_ssim))
        
        print("\n**NMSE (Normalized Mean Square Error)**")
        print("  Avg. NMSE: {:.6f}".format(avg_nmse))
        print("  Std. NMSE: {:.6f}".format(std_nmse))
        
        print("\n**NCC (Normalized Cross-Correlation)**")
        print("  Avg. NCC: {:.6f}".format(avg_ncc))
        print("  Std. NCC: {:.6f}".format(std_ncc))
        print("=" * 50)

        if detailed_results:
            save_csv_path = os.path.join(os.path.dirname(lpet_dir), "metrics_summary.csv")

            df = pd.DataFrame(detailed_results)
            
            avg_row = {
                "Filename": "AVERAGE",
                "PSNR": avg_psnr,
                "SSIM": avg_ssim,
                "NMSE": avg_nmse,
                "NCC": avg_ncc
            }
            std_row = {
                "Filename": "STD",
                "PSNR": std_psnr,
                "SSIM": std_ssim,
                "NMSE": std_nmse,
                "NCC": std_ncc
            }
            df = pd.concat([df, pd.DataFrame([avg_row, std_row])], ignore_index=True)

            try:
                df.to_csv(save_csv_path, index=False)
                print(f"\nSave to CSV: {save_csv_path}")
            except Exception as e:
                print(f"\n❌ Failed to save CSV: {e}")
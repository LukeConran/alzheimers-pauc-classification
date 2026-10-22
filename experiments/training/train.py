import os                                       #to collect the files
import json                                     #capabilities to read json files
import argparse                                 #to read arguments
import random                                   #for randomly augmenting the scans if we need data augmentation for more data?
import time, datetime                           #so we can keep track how long the hprc runs
import numpy as np                              #Lowk idk what we need this for yet, some math operations probably
import torch                                    #for all the necessary deep learning functions
from torch.utils.data import DataLoader         #To organize the files into batches
from sklearn.metrics import roc_auc_score       #AUROC and pAUC for validation / best-model selection
from models.build_model import generate_model   #The function that scaffolds the resnet we will use
from datasets.mri_dataset import MRIDataset

NUM_SEG_CLASSES = 1                             # One logit per scan (sigmoid -> P(pMCI)), shared by CE and the LibAUC losses
DEVICE = torch.device("cuda")

def set_seed(seed):
    """Sets the seed to be the same for the various libraries,
    which will be passed in via an argument (typically 42)"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For utmost reproducibility (slows speed though):
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True 

def train(args):
    set_seed(args.seed)

    train_start_time = time.time()              # Get the current time
    #------------------------------#

    os.makedirs(args.output_dir, exist_ok=True) # Create a directory for the output if one does not exist
    device = DEVICE                             # Assign CUDA as device type, if it is not available, it will fail in generate_model
    use_amp = device.type == "cuda"

    classifier, parameters = generate_model(
        model_name=args.model_name, 
        num_seg_classes=NUM_SEG_CLASSES,
        phase='train', 
        pretrain_path=args.checkpoint_pretrain
    )

    params = [{'params': parameters['base_parameters'], 'lr': args.lr},
                       {'params': parameters['new_parameters'], 'lr':args.lr*args.head_lr_mult}]
    optimizer = torch.optim.AdamW(params, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)           #NOTE hardcoded value, also should we change>
    criterion = torch.nn.BCEWithLogitsLoss()

    # Using a cache directory will help tremendously as we reuse data? 
    # But we are no longer using contrastive learning, so it might not be as helpful
    train_cache_dir = os.path.join(args.cache_dir, "train") if args.cache_dir else None
    valid_cache_dir = os.path.join(args.cache_dir, "valid") if args.cache_dir else None

    # Generate the datasets used for training and validation
    train_dataset = MRIDataset(
        json_path=args.train_json, image_dir=args.train_image_dir, cache_dir=train_cache_dir
    )
    valid_dataset = MRIDataset(
        json_path=args.valid_json, image_dir=args.valid_image_dir, cache_dir=valid_cache_dir
    )
    print(f"Length of training dataset: {len(train_dataset)}")
    print(f"Length of validation dataset: {len(valid_dataset)}")

    # Create data loaders for training and validation
    num_workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,    #sets number of workers to cpus requested in slurm
        pin_memory=True,            #makes cpu->gpu transfer faster
        persistent_workers=True,    #doesn't respawn workers each epoch
        drop_last=True,             #drops last batch that doesn't meet the same batch size
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
    )

    start_epoch = 0
    best_val_auc = 0.0

    # If want to resume from a previous training point
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        classifier.load_state_dict(checkpoint['model'])         #Would need to strip "module" here if ever using DataParallel
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch']
        best_val_auc = checkpoint.get('best_val_auc', 0.0)
        print(f"Resumed from checkpoint '{args.resume}' at epoch {start_epoch}", flush=True)

    # Output directory and keeping track of metrics per epoch
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    if args.resume and os.path.exists(metrics_path):
        with open(metrics_path) as f:
            epoch_metrics = json.load(f)
    else:
        epoch_metrics = []

    # TRAINING EPOCHS
    n_train_batches = len(train_loader)
    for epoch in range(start_epoch, args.epochs):

        # Train
        classifier.train()
        total_loss = train_correct = train_total = 0

        epoch_start = time.time()

        for i, group in enumerate(optimizer.param_groups):
            print(f"Epoch {epoch + 1} - Learning Rate Group {i}: {group['lr']:.6f}", flush=True)

        for batch_idx, batch in enumerate(train_loader):
            images, labels, idx = batch # idx unused by CE, needed later for LibAUC
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()

            # uses autocast since on an A100 GPU
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = classifier(images).squeeze(1)  # (B, 1) -> (B,)
                loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            train_correct += ((logits > 0).float() == labels).sum().item()   # logit > 0 <=> P(pMCI) > 0.5
            train_total += labels.size(0)

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == n_train_batches:
                running_loss = total_loss / train_total
                running_acc = train_correct / train_total
                print(f"  [Epoch {epoch+1}/{args.epochs}] Batch {batch_idx+1}/{n_train_batches} — "
                      f"loss: {running_loss:.4f}  acc: {running_acc:.4f}", flush=True)

        train_avg_loss = total_loss / train_total
        train_acc = train_correct / train_total
        scheduler.step()

        # Validation
        classifier.eval()
        val_loss = val_correct = val_total = 0
        val_scores, val_labels = [], []

        with torch.no_grad():
            for images, labels, _ in valid_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).float()

                # uses autocast since on an A100 GPU
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits = classifier(images).squeeze(1)
                    loss = criterion(logits, labels)

                val_loss += loss.item() * labels.size(0)
                val_correct += ((logits > 0).float() == labels).sum().item()
                val_total += labels.size(0)
                val_scores.append(torch.sigmoid(logits.float()).cpu())
                val_labels.append(labels.cpu())

        val_avg_loss = val_loss / val_total
        val_acc = val_correct / val_total
        val_scores = torch.cat(val_scores).numpy()
        val_labels = torch.cat(val_labels).numpy()
        val_auc = roc_auc_score(val_labels, val_scores)
        val_pauc = roc_auc_score(val_labels, val_scores, max_fpr=args.max_fpr)  # sklearn reports the McClish-standardized pAUC (0.5 = chance)
        
        #Checkpointing if necessary
        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(args.output_dir, f"model_{args.model_name}_bs{args.batch_size}_epoch_{epoch+1}.pth")
            torch.save({
                'epoch': epoch + 1,
                'model': classifier.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_val_auc': best_val_auc,
            }, ckpt_path)
            print(f"Saved checkpoint at epoch {epoch+1}.", flush=True)

        if val_auc > best_val_auc: # Select on full AUROC; switch to val_pauc if that's the thesis's headline metric
            best_val_auc = val_auc
            torch.save(classifier.state_dict(), os.path.join(args.output_dir, f"best_model_{args.model_name}_bs{args.batch_size}.pth"))
            print(f"New best model saved at epoch {epoch+1} with val_auc: {val_auc:.4f}", flush=True)

        epoch_time = time.time() - epoch_start
        print(f"[Epoch {epoch+1}/{args.epochs}] Train Loss: {train_avg_loss:.4f}  Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_avg_loss:.4f}  Val Acc: {val_acc:.4f}  Val AUC: {val_auc:.4f}  "
              f"Val pAUC(FPR<={args.max_fpr}): {val_pauc:.4f} | Time: {epoch_time:.1f}s", flush=True)

        #Save epoch metrics
        epoch_metrics.append({
            'epoch': epoch + 1,
            'train_loss': train_avg_loss,
            'train_acc': train_acc,
            'val_loss': val_avg_loss,
            'val_acc': val_acc,
            'val_auc': val_auc,
            'val_pauc': val_pauc,
        })
        with open(metrics_path, 'w') as f:
            json.dump(epoch_metrics, f, indent=2)
    
    #------------------------------#
    train_elapsed = time.time() - train_start_time
    print(f"Training finished at {datetime.datetime.now().isoformat(timespec='seconds')} "
          f"(Total time: {train_elapsed/3600:.2f}h, {train_elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    #Paths to directories
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--train_image_dir", type=str, required=True)
    parser.add_argument("--valid_json", type=str, required=True)
    parser.add_argument("--valid_image_dir", type=str, required=True)
    parser.add_argument("--checkpoint_pretrain", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--cache_dir", type=str)
    parser.add_argument("--resume", type=str)

    #Hyperparameters
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--model_name", type=str, default='resnet10')
    parser.add_argument("--head_lr_mult", type=float, default=10)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max_fpr", type=float, default=0.3)   # FPR cutoff for the logged validation pAUC

    args = parser.parse_args()
    #print args in a nice format
    train(args)
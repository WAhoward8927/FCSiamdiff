import json, logging, math, random, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from siamunet_diff import SiamUnet_diff

# Mobile-CDNet audit-aligned: batch=16, 200 epochs, lr=5e-4, StepLR(100, 0.1), BCE+Dice.
CFG = {
    "data": "/content/LEVIRCD_256", "out": "/content/drive/MyDrive/FCSiamdiff/LEVIR",
    "batch_size": 16, "workers": 8, "lr": 5e-4, "epochs": 200, "max_steps": 89000,
    "betas": (0.9, 0.99), "weight_decay": 1e-4, "seed": 42, "threshold": 0.5,
}
DATA, OUT = Path(CFG["data"]), Path(CFG["out"])
OUT.mkdir(parents=True, exist_ok=True)
(OUT/"test_masks"/"best").mkdir(parents=True, exist_ok=True)
(OUT/"test_masks"/"latest").mkdir(parents=True, exist_ok=True)

class LEVIR(Dataset):
    def __init__(self, split):
        self.a = sorted((DATA/split/"A").glob("*.png"))
        assert self.a, f"No images in {DATA/split/'A'}"
        self.split = split
        for p in self.a:
            assert (DATA/split/"B"/p.name).exists() and (DATA/split/"label"/p.name).exists(), p.name
    def __len__(self): return len(self.a)
    def __getitem__(self, i):
        n = self.a[i].name
        x1 = np.asarray(Image.open(self.a[i]).convert("RGB"), dtype=np.float32).transpose(2,0,1)/255.
        x2 = np.asarray(Image.open(DATA/self.split/"B"/n).convert("RGB"), dtype=np.float32).transpose(2,0,1)/255.
        y = (np.asarray(Image.open(DATA/self.split/"label"/n).convert("L")) > 0).astype(np.float32)[None]
        return torch.from_numpy(x1), torch.from_numpy(x2), torch.from_numpy(y), n

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True

def loss_fn(logp, y):
    p = logp.exp()[:, 1:2].clamp(1e-7, 1-1e-7)
    bce = F.binary_cross_entropy(p, y)
    dice = 1 - (2*(p*y).sum((1,2,3)) + 1e-7)/(p.sum((1,2,3))+y.sum((1,2,3))+1e-7)
    return bce + dice.mean(), bce.detach(), dice.mean().detach()

@torch.no_grad()
def evaluate(model, loader, device, save_dir=None):
    model.eval(); tp=fp=tn=fn=0
    if save_dir: Path(save_dir).mkdir(parents=True, exist_ok=True)
    for a,b,y,names in loader:
        a,b,y = a.to(device,non_blocking=True),b.to(device,non_blocking=True),y.to(device,non_blocking=True)
        pred = (model(a,b).exp()[:,1:2] >= CFG["threshold"])
        gt = y.bool()
        tp += (pred & gt).sum().item(); fp += (pred & ~gt).sum().item()
        tn += (~pred & ~gt).sum().item(); fn += (~pred & gt).sum().item()
        if save_dir:
            for p,g,n in zip(pred.cpu().numpy(), gt.cpu().numpy(), names):
                rgb=np.zeros((g.shape[1],g.shape[2],3),np.uint8)
                pp,gg=p[0],g[0]
                rgb[pp & gg]=(255,255,255)     # TP white
                rgb[pp & ~gg]=(255,0,0)        # FP red
                rgb[~pp & gg]=(0,255,255)      # FN cyan
                Image.fromarray(rgb).save(Path(save_dir)/n)
    total=tp+fp+tn+fn
    precision=tp/(tp+fp+1e-7); recall=tp/(tp+fn+1e-7)
    f1=2*precision*recall/(precision+recall+1e-7); iou=tp/(tp+fp+fn+1e-7)
    po=(tp+tn)/(total+1e-7)
    pe=((tp+fp)*(tp+fn)+(fn+tn)*(fp+tn))/((total+1e-7)**2)
    kappa=(po-pe)/(1-pe+1e-7)
    return {"Kappa":kappa,"F1":f1,"IoU":iou,"Precision":precision,"Recall":recall,
            "TP":int(tp),"FP":int(fp),"TN":int(tn),"FN":int(fn)}

def checkpoint(path, model, opt, sched, epoch, step, best, metrics):
    torch.save({"epoch":epoch,"global_step":step,"best_f1":best,"model":model.state_dict(),
                "optimizer":opt.state_dict(),"scheduler":sched.state_dict(),"config":CFG,"metrics":metrics},path)

def main():
    seed_all(CFG["seed"]); device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type=="cuda", "GPU runtime required"
    train_ds,val_ds,test_ds=LEVIR("train"),LEVIR("val"),LEVIR("test")
    steps_per_epoch=math.ceil(len(train_ds)/CFG["batch_size"])
    assert steps_per_epoch*CFG["epochs"]==CFG["max_steps"], (len(train_ds),steps_per_epoch,CFG)
    kw=dict(num_workers=CFG["workers"],pin_memory=True,persistent_workers=True)
    train_loader=DataLoader(train_ds,batch_size=CFG["batch_size"],shuffle=True,drop_last=False,**kw)
    val_loader=DataLoader(val_ds,batch_size=CFG["batch_size"],shuffle=False,drop_last=False,**kw)
    test_loader=DataLoader(test_ds,batch_size=CFG["batch_size"],shuffle=False,drop_last=False,**kw)
    model=SiamUnet_diff(3,2).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=CFG["lr"],betas=CFG["betas"],weight_decay=CFG["weight_decay"])
    sched=torch.optim.lr_scheduler.StepLR(opt,step_size=100,gamma=0.1)
    start=0; step=0; best=-1.
    latest=OUT/"latest.pt"
    if latest.exists():
        ck=torch.load(latest,map_location=device); model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        start,step,best=ck["epoch"]+1,ck["global_step"],ck["best_f1"]
        print(f"Resumed from epoch {start}, step {step}, best F1={best:.6f}")
    log_path=OUT/"train.log"
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(message)s",
        handlers=[logging.FileHandler(log_path,encoding="utf-8"),logging.StreamHandler()])
    logging.info("config=%s | train=%d val=%d test=%d | steps/epoch=%d | planned steps=%d",
        CFG,len(train_ds),len(val_ds),len(test_ds),steps_per_epoch,steps_per_epoch*CFG["epochs"])
    with open(OUT/"config.json","w",encoding="utf-8") as f: json.dump(CFG,f,indent=2)
    metrics_file=open(OUT/"metrics.jsonl","a",encoding="utf-8")
    for epoch in range(start,CFG["epochs"]):
        if step >= CFG["max_steps"]: break
        model.train(); losses=[]
        for a,b,y,_ in train_loader:
            if step >= CFG["max_steps"]: break
            a,b,y=a.to(device,non_blocking=True),b.to(device,non_blocking=True),y.to(device,non_blocking=True)
            opt.zero_grad(set_to_none=True); l,_,_=loss_fn(model(a,b),y); l.backward(); opt.step()
            step+=1; losses.append(l.item())
            if step % 50 == 0: logging.info("epoch=%03d step=%05d/%05d loss=%.5f lr=%.7g",epoch+1,step,CFG["max_steps"],np.mean(losses[-50:]),opt.param_groups[0]["lr"])
        val=evaluate(model,val_loader,device); val.update({"epoch":epoch+1,"global_step":step,"train_loss":float(np.mean(losses)),"lr":opt.param_groups[0]["lr"]})
        logging.info("VAL %s",json.dumps(val,sort_keys=True)); metrics_file.write(json.dumps(val)+"\n"); metrics_file.flush()
        improved=val["F1"]>best
        if improved: best=val["F1"]; checkpoint(OUT/"best.pt",model,opt,sched,epoch,step,best,val)
        checkpoint(latest,model,opt,sched,epoch,step,best,val); sched.step()
    # Evaluate the exact stored checkpoints; preserve separate, auditable overlays.
    for tag,path in (("best",OUT/"best.pt"),("latest",OUT/"latest.pt")):
        ck=torch.load(path,map_location=device); model.load_state_dict(ck["model"])
        m=evaluate(model,test_loader,device,OUT/"test_masks"/tag); m.update({"checkpoint":tag,"epoch":ck["epoch"]+1,"global_step":ck["global_step"]})
        logging.info("TEST %s",json.dumps(m,sort_keys=True)); metrics_file.write(json.dumps(m)+"\n"); metrics_file.flush()
        with open(OUT/f"test_{tag}_metrics.json","w") as f: json.dump(m,f,indent=2)
    metrics_file.close()
if __name__ == "__main__": main()

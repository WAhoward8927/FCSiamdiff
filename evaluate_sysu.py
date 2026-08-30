import sys,torch,json
from pathlib import Path
from train_sysu import SYSU,evaluate,SiamUnet_diff,CFG
out=Path(CFG["out"]);dev=torch.device("cuda");dl=torch.utils.data.DataLoader(SYSU("test"),batch_size=16,shuffle=False,num_workers=8,pin_memory=True,persistent_workers=True)
for tag in ("best","latest"):
 z=torch.load(out/f"{tag}.pt",map_location=dev);m=SiamUnet_diff(3,2).to(dev);m.load_state_dict(z["model"]);r=evaluate(m,dl,dev,out/"test_masks"/tag);r.update(checkpoint=tag,epoch=z["epoch"]+1,global_step=z["global_step"]);json.dump(r,open(out/f"test_{tag}_metrics.json","w"),indent=2);print(tag,json.dumps(r))

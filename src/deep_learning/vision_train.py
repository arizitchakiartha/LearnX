"""Image classification for general image classification.
Dataset structure: root/{train,val,test}/{class_name}/*.jpg
"""
import argparse
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets,transforms
from src.deep_learning.vision_models import get_vision_model
from src.evaluation.evaluation import classification_metrics,expected_calibration_error
from src.visualization.visualization import plot_classification,save


def loaders(root,batch):
    # Split by participant/specimen/source BEFORE augmentation; check cross-split near-duplicates.
    # TODO: harmonize labels and reserve external datasets for cross-domain experiments.
    normalize=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    train_tf=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.ToTensor(),normalize])
    eval_tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),normalize])
    data={s:datasets.ImageFolder(Path(root)/s,transform=train_tf if s=="train" else eval_tf) for s in ["train","val","test"]}
    if any(d.class_to_idx!=data["train"].class_to_idx for d in data.values()):
        raise ValueError("Train/validation/test must contain the same class folders")
    return {s:DataLoader(d,batch_size=batch,shuffle=s=="train",num_workers=0) for s,d in data.items()},data["train"].classes


def epoch(model,loader,device,loss_fn,optimizer=None):
    training=optimizer is not None; model.train(training); total=0; labels=[]; probs=[]
    with torch.set_grad_enabled(training):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if training: optimizer.zero_grad()
            logits=model(x); loss=loss_fn(logits,y)
            if training: loss.backward(); optimizer.step()
            total+=loss.item()*len(y); labels.extend(y.cpu().tolist())
            probs.append(logits.detach().softmax(1).cpu().numpy())
    prob=np.concatenate(probs); y=np.asarray(labels); pred=prob.argmax(1)
    return total/len(y),y,pred,prob


def run(args):
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    device=torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    data,classes=loaders(args.data,args.batch); labels=np.arange(len(classes))
    out=Path("outputs/vision")/args.model; out.mkdir(parents=True,exist_ok=True)
    model=get_vision_model(args.model,len(classes),args.pretrained).to(device)
    loss_fn=nn.CrossEntropyLoss(); opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    best=-1; history=[]
    for i in range(args.epochs):
        tr,yt,pt,_=epoch(model,data["train"],device,loss_fn,opt)
        va,y,p,pr=epoch(model,data["val"],device,loss_fn)
        score=classification_metrics(y,p,pr,labels)["f1_macro"]
        record={"epoch":i+1,"train_loss":tr,"val_loss":va,"train_accuracy":float((yt==pt).mean()),"val_f1":score}
        history.append(record); print(record)
        if score>best:
            best=score; torch.save(model.state_dict(),out/"best_weights.pth")
    model.load_state_dict(torch.load(out/"best_weights.pth",map_location=device,weights_only=True))
    _,y,p,pr=epoch(model,data["test"],device,loss_fn)
    metrics=classification_metrics(y,p,pr,labels); metrics["ece"]=expected_calibration_error(y,pr,labels)
    pd.DataFrame([metrics]).to_csv(out/"test_metrics.csv",index=False)
    pd.DataFrame({"class_index":labels,"class_name":classes}).to_csv(out/"classes.csv",index=False)
    hist=pd.DataFrame(history); hist.to_csv(out/"history.csv",index=False)
    ax=hist.plot(x="epoch",y=["train_loss","val_loss"]); save(ax.figure,out/"loss_curves.png")
    plot_classification(y,p,pr,labels,out)
    # TODO: add ordinal losses, Grad-CAM, corruption tests and quantization if required.

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",required=True); p.add_argument("--model",default="cnn",choices=["cnn","resnet18","mobilenet_v3","efficientnet_b0","convnext_tiny"]); p.add_argument("--epochs",type=int,default=10); p.add_argument("--batch",type=int,default=16); p.add_argument("--pretrained",action="store_true")
    args=p.parse_args()
    if args.epochs<1: p.error("epochs must be positive")
    run(args)

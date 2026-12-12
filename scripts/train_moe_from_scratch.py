#!/usr/bin/env python3
"""Train separate larger `insept_moe` ScratchMoEGPT on GPU. From scratch. No Qwen."""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import torch

from chat_masking import render_chat
from scratch_moe import MoEConfig, ScratchMoEGPT, insept_moe_big_config

def render_conversations_jsonl(path: Path) -> list[str]:
    if not path.exists(): return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        row = json.loads(line)
        if "messages" in row:
            out.append(render_chat(row["messages"]))
        elif "text" in row:
            out.append(row["text"])
    return out

def lr_at(step,total,warmup,base):
    if step < warmup:return base*(step+1)/max(warmup,1)
    prog=(step-warmup)/max(total-warmup,1); return base*.5*(1+math.cos(math.pi*min(max(prog,0),1)))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--tokenizer",type=Path,default=ROOT/"tokenizer"/"tokenizer.json"); ap.add_argument("--corpus",type=Path,default=ROOT/"data"/"seed_corpus.txt"); ap.add_argument("--enriched",type=Path,default=ROOT/"data"/"enriched_corpus.txt"); ap.add_argument("--conversations",type=Path,default=ROOT/"data"/"conversations.jsonl"); ap.add_argument("--qa",type=Path,default=ROOT/"data"/"conversations_qa.jsonl"); ap.add_argument("--out",type=Path,default=ROOT/"insept_moe"); ap.add_argument("--steps",type=int,default=1000); ap.add_argument("--batch-size",type=int,default=1); ap.add_argument("--seq",type=int,default=512); ap.add_argument("--dim",type=int,default=768); ap.add_argument("--layers",type=int,default=12); ap.add_argument("--heads",type=int,default=12); ap.add_argument("--num-experts",type=int,default=4); ap.add_argument("--top-k",type=int,default=1); ap.add_argument("--lr",type=float,default=3e-4); ap.add_argument("--warmup-steps",type=int,default=50); ap.add_argument("--max-tokens",type=int,default=500_000); ap.add_argument("--aux-loss-weight",type=float,default=.01); ap.add_argument("--dropout",type=float,default=0.0); ap.add_argument("--grad-clip",type=float,default=1.0); ap.add_argument("--gradient-checkpointing",action="store_true"); ap.add_argument("--big-config",action="store_true",help="use insept_moe_big_config (356M)"); ap.add_argument("--dry-run",action="store_true"); ap.add_argument("--seed",type=int,default=42); args=ap.parse_args(); random.seed(args.seed);torch.manual_seed(args.seed)

    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(args.tokenizer)); vocab_size=tok.get_vocab_size(); 
    if args.big_config:
        cfg=insept_moe_big_config(vocab_size); cfg.gradient_checkpointing=args.gradient_checkpointing
    else:
        cfg=MoEConfig(vocab_size=vocab_size,dim=args.dim,layers=args.layers,heads=args.heads,seq=args.seq,num_experts=args.num_experts,top_k=args.top_k,expert_mult=4,dropout=args.dropout,aux_loss_weight=args.aux_loss_weight,gradient_checkpointing=args.gradient_checkpointing)
    print("cfg",cfg,flush=True); 
    # param count on meta first
    with torch.device("meta"):
        meta=ScratchMoEGPT(cfg); n_params=meta.n_params(); print(f"params={n_params:,} ({n_params/1e6:.1f}M); total={n_params}",flush=True); del meta

    if args.dry_run:return

    # Build token stream
    ids=[]; 
    def add(text):
        ids.extend(tok.encode(text,add_special_tokens=False).ids); 
    for p in [args.corpus,args.enriched]:
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for line in f:
                    add(line)
                    if len(ids)>=args.max_tokens*.6:break
    for extra in [render_conversations_jsonl(args.conversations), render_conversations_jsonl(args.qa)]:
        for text in extra:
            if len(ids)>=args.max_tokens:break
            add(text)
    if len(ids)<args.seq+1:
        raise SystemExit("Not enough training tokens")
    data=torch.tensor(ids[:args.max_tokens],dtype=torch.long)
    print("training tokens",len(data),flush=True)
    print("stream contains Q&A + synthetic + QRaMola + vocab etc where supplied; real provenance/eval separate.",flush=True)
    device="cuda" if torch.cuda.is_available() else "cpu"; print("device",device,flush=True); model=ScratchMoEGPT(cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01); scaler=torch.amp.GradScaler("cuda",enabled=device=="cuda"); model.train();t0=time.time();history=[]
    for step in range(1,args.steps+1):
        starts=torch.randint(0,len(data)-cfg.seq-1,(args.batch_size,)); x=torch.stack([data[i:i+cfg.seq] for i in starts]).to(device); y=torch.stack([data[i+1:i+cfg.seq+1] for i in starts]).to(device); lr=lr_at(step,args.steps,args.warmup_steps,args.lr); 
        for g in opt.param_groups:g["lr"]=lr
        opt.zero_grad(set_to_none=True); 
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"): loss=model.total_loss(x,y); ce=torch.nn.functional.cross_entropy(model(x).reshape(-1,vocab_size),y.reshape(-1),ignore_index=-100) if False else loss - model.aux_loss(); aux=model.aux_loss(); print_aux=float(aux.detach().cpu()); 
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip);scaler.step(opt);scaler.update(); 
        if step==1 or step%25==0:
            rec={"step":step,"loss":float(loss.detach().cpu()),"ce_approx":float(loss.detach().cpu())-print_aux,"aux":print_aux,"lr":lr,"time":time.time()-t0}; history.append(rec); print(rec,flush=True); print("router_util",[[round(v,3) for v in layer] for layer in model.router_utilization()[:3]],flush=True)
    args.out.mkdir(parents=True,exist_ok=True); payload={"model":model.state_dict(),"config":cfg.__dict__,"architecture":"ScratchMoEGPT","n_params":n_params,"steps":args.steps,"history":history,"note":"Separate proper MoE; random-init; no pretrained; no checkpoint merging; output quality unproven."}; torch.save(payload,args.out/"last.pt"); print("saved",args.out/"last.pt",flush=True)

if __name__=="__main__":main()

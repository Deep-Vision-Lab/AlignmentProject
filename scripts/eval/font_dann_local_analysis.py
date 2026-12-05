"""Local, read-only checkpoint diagnostics. No training or network operations."""
from __future__ import annotations
import gc
import hashlib
import itertools
import json
import math
import subprocess
from collections import Counter, defaultdict
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
import torch
from scipy.ndimage import label as component_label
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import prepare_image
from evaluate import match_features, region_mask, score_mask, MATCH_VERSION, resolved_match_settings
from losses import positive_dtw_loss, alignment_tokens
from parameters import Config
from text_embedding import OrthogonalCharEmbedding
from train import build_model

REPS = ('local', 'context', 'fused')
EXTRA_TRAINING_FIELDS = {'font_blank_confidence', 'font_min_ink_pixels', 'balance_font_domains',
                         'local_positive_dtw_weight', 'checkpoint_selection'}


def local_file(path):
    path = Path(path)
    return path.is_file() and not (getattr(path.stat(), 'st_flags', 0) & 0x40000000)


def require_local(path):
    path = Path(path)
    if not local_file(path):
        raise FileNotFoundError(f'Not materialized locally; skipped without downloading: {path}')
    return path


def digest_file(path):
    digest = hashlib.sha256()
    with require_local(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_state(module):
    digest = hashlib.sha256()
    for key, tensor in sorted(module.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(key.encode()); digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode()); digest.update(array.tobytes())
    return digest.hexdigest()


def clean_json(value):
    if isinstance(value, dict): return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean_json(v) for v in value]
    if isinstance(value, np.ndarray): return clean_json(value.tolist())
    if isinstance(value, np.generic): return clean_json(value.item())
    if isinstance(value, Path): return str(value)
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def save_json(path, value):
    Path(path).write_text(json.dumps(clean_json(value), indent=2, ensure_ascii=False), encoding='utf-8')


def figure(ctx, fig, name):
    fig.savefig(ctx.out / (name + '.png'), dpi=130, bbox_inches='tight')
    from IPython.display import display
    display(fig); plt.close(fig)


def table(ctx, frame, name):
    frame.to_csv(ctx.out / (name + '.csv'), index=False)
    from IPython.display import display
    display(frame)


def setup(root, run, output_suffix='_analysis'):
    root = Path(root).resolve(); folder = root / 'Weights' / run
    ctx = SimpleNamespace(root=root, folder=folder, out=root / 'Results/Evaluation' / (run + output_suffix),
                          rng=np.random.default_rng(42), features={}, refs={}, checkpoints={}, seed=42)
    ctx.out.mkdir(parents=True, exist_ok=True)
    ctx.branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=root, text=True).strip()
    assert ctx.branch == 'font-invariant-adversarial-training', ctx.branch
    ctx.commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    ctx.devices = dict(cuda=torch.cuda.is_available(), mps=torch.backends.mps.is_available(), cpu=True)
    # Soft-DTW has a scalar recurrence. Small-batch CPU is efficient and bounded on Apple Silicon.
    ctx.device = torch.device('cuda' if ctx.devices['cuda'] else 'cpu')
    torch.set_num_threads(2)
    ctx.hashes_before = {str(p): digest_file(p) for p in sorted(folder.glob('*.pt')) if local_file(p)}
    ctx.history = json.loads(require_local(folder / 'history.json').read_text())
    ctx.source_audit = {}
    for filename in ('font_adversarial.py', 'parameters.py', 'model.py', 'train.py'):
        path = require_local(root / filename)
        ctx.source_audit[filename] = dict(sha256=digest_file(path))
    source = require_local(root / 'font_adversarial.py').read_text()
    ctx.source_audit['loss_mismatch'] = ('< .95' in source and 'balance_font_domains' not in source)
    ctx.checkpoints, ctx.inference_names = checkpoint_metadata(folder, ctx.history)
    a = ctx.checkpoints['best']
    if 'latest' in ctx.inference_names:
        b = ctx.checkpoints['latest']
        assert a['config'] == b['config'] and a['split_ids'] == b['split_ids']
    ctx.saved_config = a['config']; ctx.split_ids = a['split_ids']
    assert hashlib.sha256(json.dumps(ctx.split_ids, sort_keys=True).encode()).hexdigest() == a['split_manifest_sha256']
    known = {f.name for f in fields(Config)}
    ctx.extra_fields = {k: v for k, v in ctx.saved_config.items() if k not in known}
    assert set(ctx.extra_fields) <= EXTRA_TRAINING_FIELDS, ctx.extra_fields
    # Reconstruction-only adapter: the unrecognized saved fields do not change forward architecture.
    ctx.cfg = Config(**{k: v for k, v in ctx.saved_config.items() if k in known})
    ctx.threshold = ctx.saved_config['font_blank_confidence']
    ctx.min_ink = ctx.saved_config['font_min_ink_pixels']
    ctx.matcher = resolved_match_settings(dict(similarity_mode='cosine', candidate_similarity_mode='cosine'))
    ctx.baselines = []
    for p in sorted((root / 'Weights').glob('*/checkpoint_best.pt')):
        if p.parent != folder:
            ctx.baselines.append(dict(path=str(p), materialized=local_file(p),
                                      status='not a verified matched ArabicData2 baseline' if local_file(p) else 'cloud-only; not opened'))
    save_json(ctx.out / 'configuration.json', dict(config=ctx.saved_config, extra_saved_fields=ctx.extra_fields,
              source=ctx.source_audit, branch=ctx.branch, commit=ctx.commit, devices=ctx.devices,
              chosen_device=str(ctx.device), matcher=ctx.matcher, match_version=MATCH_VERSION,
              baseline_inventory=ctx.baselines, inference_checkpoints=ctx.inference_names,
              checkpoint_metadata_sources={k:v['analysis_metadata_source'] for k,v in ctx.checkpoints.items()}))
    print('Branch:', ctx.branch, '| checkpoint epochs:', {k:v['epoch'] for k,v in ctx.checkpoints.items()})
    print('Devices:', ctx.devices, '| using', ctx.device, '(CPU for bounded Soft-DTW diagnostics on this Mac)')
    print('Saved fields absent from local Config:', ctx.extra_fields)
    print('Local training loss source differs from saved blank/balancing configuration:', ctx.source_audit['loss_mismatch'])
    print('Checkpoints available for fresh inference:', ', '.join(ctx.inference_names))
    if 'latest' not in ctx.inference_names:
        print('Latest weights are unavailable locally. Latest-epoch training/validation values come from history.json only; no latest feature comparison or download is performed.')
    return ctx


def checkpoint_metadata(folder, history):
    """Require best weights; never open an offloaded optional latest checkpoint."""
    checkpoints = {}
    names = []
    for name in ('best', 'latest'):
        path = Path(folder) / f'checkpoint_{name}.pt'
        if name == 'latest' and not local_file(path):
            checkpoints[name] = dict(epoch=history[-1]['epoch'], metrics=history[-1],
                analysis_metadata_source='history.json only; latest checkpoint not opened',
                available_for_inference=False)
            continue
        raw = torch.load(require_local(path), map_location='cpu', weights_only=False)
        checkpoints[name] = {k:v for k,v in raw.items()
                            if k not in ('model', 'optimizer', 'rng_states', 'text_embedding')}
        checkpoints[name].update(analysis_metadata_source=path.name, available_for_inference=True)
        names.append(name)
        del raw
        gc.collect()
    return checkpoints, tuple(names)


def training_analysis(ctx):
    rows=[]
    for entry in ctx.history:
        for split in ('train', 'validation'):
            row={'epoch':entry['epoch'],'split':split}
            for k,v in entry[split].items():
                if isinstance(v,(float,int)) or v is None: row[k]=v
            row.update({'grad_'+k:v for k,v in (entry[split].get('gradients') or {}).items()})
            rows.append(row)
    frame=pd.DataFrame(rows);ctx.history_frame=frame
    panels=[('total_loss','Total objective'),('positive_dtw','Positive FUSED DTW'),
            ('strong_neg_loss','Strong-negative loss'),('local_wrong_letter_loss','Wrong-letter loss'),
            ('order_loss','Order-negative loss'),('positive_vs_order_gap','Positive / order cost gap'),
            ('font_loss','Logged head CE (before loss weight)'),('font_balanced_accuracy','Domain head balanced accuracy'),
            ('grl_coefficient','GRL coefficient'),('grad_global_mean','Mean batch gradient norm'),
            ('grad_global_max','Largest batch gradient norm'),('grad_grad_nonfinite','Nonfinite gradient count')]
    fig,axes=plt.subplots(4,3,figsize=(16,14),constrained_layout=True)
    for ax,(key,title) in zip(axes.flat,panels):
        for split,g in frame.groupby('split'):
            if key in g:ax.plot(g.epoch,g[key],label=split,marker='.',ms=3)
        ax.set(title=title,xlabel='Epoch');ax.grid(alpha=.2)
        if key=='font_balanced_accuracy':ax.axhline(.5,color='gray',ls='--',label='2-domain chance')
        ax.legend(fontsize=7)
    figure(ctx,fig,'training_curves')
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    train=frame.query('split == "train"')
    for module in ('cnn','transformer','fusion','font'):
        ax.plot(train.epoch,train['grad_'+module+'_mean'],label=module)
    ax.set(yscale='log',xlabel='Epoch',ylabel='Mean gradient L2 norm',title='Logged parameter-gradient norms by module')
    ax.legend();ax.grid(alpha=.2);figure(ctx,fig,'module_gradient_norms')
    summary=[]
    for name,s in ctx.checkpoints.items():
        for split in ('train','validation'):
            m=s['metrics'][split]
            summary.append(dict(checkpoint=name,epoch=s['epoch'],split=split,
                metadata_source=s['analysis_metadata_source'],weights_available=s['available_for_inference'],
                **{k:m.get(k) for k in ('total_loss','positive_dtw','strong_neg_loss','local_wrong_letter_loss',
                                      'order_loss','order_success_rate','font_loss','font_balanced_accuracy','grl_coefficient')}))
    ctx.training_summary=pd.DataFrame(summary);table(ctx,ctx.training_summary,'checkpoint_history_comparison')
    frame.to_csv(ctx.out/'loss_history.csv',index=False)
    last=ctx.history[-1];first=ctx.history[0]
    ctx.training_findings=dict(best_epoch=ctx.checkpoints['best']['epoch'], latest_epoch=ctx.checkpoints['latest']['epoch'],
        best_validation_loss=ctx.checkpoints['best']['metrics']['validation']['total_loss'],
        latest_validation_loss=last['validation']['total_loss'],
        latest_positive_generalization_gap=last['validation']['positive_dtw']-last['train']['positive_dtw'],
        initial_positive_gap=first['validation']['positive_dtw']-first['train']['positive_dtw'],
        nonfinite_gradient_epochs=sum(bool(r['train'].get('gradients',{}).get('grad_nonfinite',0)) for r in ctx.history),
        latest_validation_order_success=last['validation']['order_success_rate'])
    print(json.dumps(ctx.training_findings,indent=2))
    print('No matching raw training stdout log was found in the local run folder; history.json and checkpoint metrics are the saved structured training logs.')
    print('Train metrics are collected online with augmentation; validation is deterministic. Their gap is not a clean no-augmentation generalization estimate.')


def inventory(ctx):
    rows=[]
    for split,ids in ctx.split_ids.items():
        for sid in ids:
            book,line=sid.split(':',1);base=ctx.root/'DataSet/ArabicData2'/book
            image=base/'images'/(line+'.png');text=base/'text'/(line+'.txt')
            rows.append(dict(sample_id=sid,book=book,split=split,page=book+':'+line.rsplit('_line_',1)[0],
                image=str(image),text=str(text),local_image=local_file(image),local_text=local_file(text)))
    ctx.inventory=pd.DataFrame(rows)
    for a,b in itertools.combinations(ctx.split_ids,2):
        assert not set(ctx.inventory.query('split == @a').page)&set(ctx.inventory.query('split == @b').page)
    counts=ctx.inventory.groupby(['split','book']).agg(saved_lines=('sample_id','size'),local_images=('local_image','sum'),
                                                              local_transcripts=('local_text','sum')).reset_index()
    table(ctx,counts,'data_availability')
    selected=[]
    for (split,book),g in ctx.inventory[ctx.inventory.local_image].groupby(['split','book']):
        # Fixed membership; prioritize existing local transcripts only for reference coverage.
        g=g.sample(frac=1,random_state=ctx.seed).sort_values('local_text',ascending=False,kind='stable')
        limit=32 if split=='train' else 12 if split=='val' else len(g)
        selected.extend(g.head(limit).to_dict('records'))
    ctx.records={r['sample_id']:r for r in selected}
    save_json(ctx.out/'sample_manifest.json',selected)
    print('Feature sample:',pd.DataFrame(selected).groupby(['split','book']).size().to_dict())
    print('Named books are manuscript/domain proxies, not independently verified typeface labels.')


def load_inference(ctx,name):
    raw=torch.load(require_local(ctx.folder/f'checkpoint_{name}.pt'),map_location='cpu',weights_only=False)
    model=build_model(ctx.cfg,initialize=False)
    model.load_state_dict(raw['model'],strict=True)
    text=OrthogonalCharEmbedding(ctx.cfg.embedding_dim,ctx.cfg.text_vocab_size,ctx.cfg.text_embedding_seed)
    text.load_state_dict(raw['text_embedding'],strict=True)
    text.letter_evidence_prior = raw.get('letter_evidence_prior')
    model.eval().requires_grad_(False);text.eval().requires_grad_(False)
    fingerprint=(digest_state(model),digest_state(text))
    del raw;gc.collect()
    return model.to(ctx.device),text,fingerprint


def encode_image(ctx,model,path):
    """Image-only inference boundary: no text path, transcript, label, mask, or lexicon."""
    c=ctx.cfg;require_local(path)
    image,tensor,geo=prepare_image(path,(c.image_height,c.image_width),c.grayscale,c.crop,binarize=c.binarize,
        preserve_aspect_ratio=c.preserve_aspect_ratio,original_image_size=c.original_image_size,
        window_width=c.window_width,window_stride=c.window_stride,foreground_threshold=c.space_foreground_threshold)
    with torch.no_grad():
        inp=[tensor.to(ctx.device)] if c.variable_length_windows else tensor[None].to(ctx.device)
        conf=[geo['space_confidence']] if c.variable_length_windows else torch.tensor(geo['space_confidence'],device=ctx.device)[None]
        out=model(inp,space_confidence=conf)
    valid=out['token_valid'][0]
    gray=np.asarray(image.convert('L'),dtype=np.float32)/255
    border=np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1]));paper=float(np.median(border))
    if abs(paper-.5)<.08:paper=float(np.median(gray))
    fg=abs(gray-paper)>.18
    starts=out['window_starts'][0][valid].cpu().numpy()
    ink=np.array([fg[:,int(s):min(int(s)+c.window_width,geo['real_width'])].sum() for s in starts])
    confidence=out['space_confidence'][0][valid].float().cpu().numpy()
    return dict(path=str(path),geometry=geo,physical=out['physical_window_indices'][0][valid].cpu().numpy(),
        starts=starts,confidence=confidence,ink=ink,
        include=(confidence<ctx.threshold)&(ink>=ctx.min_ink),
        features={k:out[k][0][valid].float().cpu().numpy() for k in REPS})


def encode_all(ctx):
    ctx.state_verifications={}
    for name in ctx.inference_names:
        model,text,before=load_inference(ctx,name)
        ctx.features[name]={}
        for index,(sid,r) in enumerate(ctx.records.items()):
            ctx.features[name][sid]=encode_image(ctx,model,r['image'])
            if (index+1)%25==0:print(name,'encoded',index+1,'/',len(ctx.records),flush=True)
        # Fixed character references: BEST FUSED occupancy, once, shared across representations/checkpoints.
        if name=='best':
            ctx.reference_text_state={k:v.clone() for k,v in text.state_dict().items()}
            for sid,r in ctx.records.items():
                if not local_file(r['text']):continue
                value=require_local(r['text']).read_text(encoding='utf-8-sig').strip()
                f=ctx.features['best'][sid]
                with torch.no_grad():
                    _,stats,_,alignment=positive_dtw_loss(torch.tensor(f['features']['fused'])[None], [value],text,ctx.cfg,
                        return_alignments=True,background_confidence=torch.tensor(f['confidence'])[None])
                if not stats['evaluated'] or alignment[0] is None:continue
                tokens=np.array(alignment_tokens(value,ctx.cfg));mass=alignment[0].detach().cpu().numpy()
                total=mass.sum(1);indices=mass.argmax(1)
                posterior=np.divide(mass.max(1),total,out=np.zeros_like(total),where=total>1e-6)
                labels=tokens[indices].astype(object);labels[(posterior<.55)|(total<.1)|(labels==' ')]=None
                ctx.refs[sid]=dict(labels=labels,confidence=posterior,source='best FUSED Soft-DTW pseudo-label; not reviewed')
            print('Shared pseudo-label reference lines:',len(ctx.refs))
        else:
            assert all(torch.equal(ctx.reference_text_state[k],v) for k,v in text.state_dict().items())
        assert before==(digest_state(model),digest_state(text))
        ctx.state_verifications[name]=dict(unchanged=True,model_sha256=before[0],text_sha256=before[1])
        del model,text;gc.collect()
    for name,items in ctx.features.items():
        for sid,f in items.items():
            if name=='latest':
                np.testing.assert_array_equal(f['starts'],ctx.features['best'][sid]['starts'])
    save_json(ctx.out/'state_verification.json',ctx.state_verifications)


def arrays(ctx,name,rep,split='test',labelled=False,per_line=50):
    rng=np.random.default_rng(ctx.seed);xs=[];ys=[];letters=[];lines=[]
    for sid,f in ctx.features[name].items():
        r=ctx.records[sid]
        if r['split']!=split:continue
        keep=np.flatnonzero(f['include'])
        if labelled:
            if sid not in ctx.refs:continue
            keep=keep[[ctx.refs[sid]['labels'][i] is not None for i in keep]]
        if not len(keep):continue
        if len(keep)>per_line:keep=rng.choice(keep,per_line,replace=False)
        xs.extend(f['features'][rep][keep]);ys.extend([r['book']]*len(keep));lines.extend([sid]*len(keep))
        if labelled:letters.extend(ctx.refs[sid]['labels'][keep])
    return np.asarray(xs),np.asarray(ys),np.asarray(lines),np.asarray(letters)


def normalized(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)


def feature_and_letter_metrics(ctx):
    rows=[];similar=[];dists={};rng=np.random.default_rng(ctx.seed)
    for name in ctx.inference_names:
        for rep in REPS:
            x,font,line,_=arrays(ctx,name,rep)
            z=normalized(x);xc=x-x.mean(0)
            eig=np.linalg.eigvalsh(xc.T@xc/max(1,len(xc)-1)).clip(0)
            p=eig/max(eig.sum(),1e-12);effective=float(np.exp(-(p[p>0]*np.log(p[p>0])).sum()))
            zn=z-z.mean(0);zeig=np.linalg.eigvalsh(zn.T@zn/max(1,len(zn)-1)).clip(0)
            zp=zeig/max(zeig.sum(),1e-12)
            normalized_rank=float(np.exp(-(zp[zp>0]*np.log(zp[zp>0])).sum()))
            a=rng.integers(0,len(x),6000);b=rng.integers(0,len(x),6000);valid=line[a]!=line[b]
            cos=(z[a[valid]]*z[b[valid]]).sum(1);dists[name,rep]=cos
            rows.append(dict(checkpoint=name,representation=rep,split='local test-image subset',windows=len(x),
                lines=len(set(line)),mean_feature_variance=float(x.var(0).mean()),effective_rank=effective,
                normalized_feature_variance=float(z.var(0).mean()),normalized_effective_rank=normalized_rank,
                centered_trace=float(eig.sum()),top_eigenvalue_fraction=float(eig[-1]/max(eig.sum(),1e-12)),
                mean_pair_cosine=float(cos.mean()),cosine_p05=float(np.quantile(cos,.05)),cosine_p95=float(np.quantile(cos,.95))))
            for split in ('train','val','test'):
                lx,lf,ll,labels=arrays(ctx,name,rep,split,labelled=True,per_line=75)
                if len(lx)<2:continue
                lz=normalized(lx);groups=defaultdict(list)
                for i,(f,l) in enumerate(zip(lf,labels)):groups[(f,l)].append(i)
                categories=defaultdict(list)
                # Equal-character sampling limits frequent-letter domination; different physical lines required.
                fonts=sorted(set(lf));chars=sorted(set(labels))
                for letter in chars:
                    for _ in range(80):
                        for font in fonts:
                            candidates=groups.get((font,letter),[])
                            if len(candidates)>1:
                                i,j=rng.choice(candidates,2,replace=False)
                                if ll[i]!=ll[j]:categories['same_letter_same_font'].append(float(lz[i]@lz[j]))
                        if len(fonts)==2:
                            ca=groups.get((fonts[0],letter),[]);cb=groups.get((fonts[1],letter),[])
                            if ca and cb:
                                i=int(rng.choice(ca));j=int(rng.choice(cb))
                                categories['same_letter_cross_font'].append(float(lz[i]@lz[j]))
                                different=np.flatnonzero((lf==fonts[1])&(labels!=letter))
                                if len(different):categories['different_letter_cross_font'].append(float(lz[i]@lz[int(rng.choice(different))]))
                for category,values in categories.items():
                    similar.append(dict(checkpoint=name,representation=rep,split=split,category=category,
                        cosine_mean=np.mean(values),cosine_std=np.std(values),sampled_pairs=len(values),
                        labelled_lines=len(set(ll)),unique_characters=len(set(labels)),label_source='shared best-FUSED DTW pseudo-labels'))
    ctx.feature_metrics=pd.DataFrame(rows);ctx.letter_metrics=pd.DataFrame(similar)
    table(ctx,ctx.feature_metrics,'feature_metrics');table(ctx,ctx.letter_metrics,'letter_similarity')
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for ax,rep in zip(axes,REPS):
        for name in ctx.inference_names:ax.hist(dists[name,rep],bins=50,alpha=.5,density=True,label=name)
        ax.set(title=rep,xlabel='Cosine between windows on distinct test lines',ylabel='Density');ax.legend()
    figure(ctx,fig,'cosine_distributions')
    fig,axes=plt.subplots(1,3,figsize=(16,4),constrained_layout=True)
    for ax,rep in zip(axes,REPS):
        g=ctx.letter_metrics.query('checkpoint == "best" and split == "test" and representation == @rep')
        ax.bar(range(len(g)),g.cosine_mean if len(g) else [],color=['#6688bb','#55aa88','#cc8866'][:len(g)])
        ax.set_xticks(range(len(g)),[s.replace('_','\n') for s in g.category],fontsize=7)
        ax.set(title=rep+' — shared pseudo-labels',ylabel='Mean cosine')
    figure(ctx,fig,'letter_discrimination')
    fig,axes=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
    for col,rep in enumerate(REPS):
        x,font,line,_=arrays(ctx,'best',rep);xy=PCA(n_components=2,random_state=ctx.seed).fit_transform(normalized(x))
        for f in sorted(set(font)):
            keep=font==f;axes[0,col].scatter(*xy[keep].T,s=5,alpha=.35,label=f)
        axes[0,col].set_title(rep+' — domain');axes[0,col].legend(fontsize=8)
        lx,lf,ll,chars=arrays(ctx,'best',rep,labelled=True)
        if len(lx)>2:
            xy=PCA(n_components=2).fit_transform(normalized(lx));frequent=[x for x,_ in Counter(chars).most_common(6)]
            for char in frequent:
                keep=chars==char;axes[1,col].scatter(*xy[keep].T,s=10,alpha=.5,label=char)
            axes[1,col].legend(fontsize=8);axes[1,col].set_title(rep+' — top six pseudo-characters')
    figure(ctx,fig,'feature_space_pca')


def bootstrap_line_accuracy(truth,pred,line,seed=42):
    unique=np.unique(line);rng=np.random.default_rng(seed);values=[]
    per={k:np.flatnonzero(line==k) for k in unique}
    for _ in range(300):
        ids=np.concatenate([per[k] for k in rng.choice(unique,len(unique),replace=True)])
        if len(set(truth[ids]))==2:values.append(balanced_accuracy_score(truth[ids],pred[ids]))
    return np.quantile(values,[.025,.975]).tolist() if values else [None,None]


def probes(ctx):
    rows=[];fig,axes=plt.subplots(len(ctx.inference_names),3,figsize=(12,4*len(ctx.inference_names)),constrained_layout=True,squeeze=False)
    for ri,name in enumerate(ctx.inference_names):
        for ci,rep in enumerate(REPS):
            x,y,l,_=arrays(ctx,name,rep,'train',per_line=40)
            xt,yt,lt,_=arrays(ctx,name,rep,'test',per_line=40)
            probe=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',max_iter=1500,random_state=42))
            probe.fit(x,y);pred=probe.predict(xt)
            lo,hi=bootstrap_line_accuracy(yt,pred,lt)
            probs=probe.predict_proba(xt);classes=probe[-1].classes_
            line_pred=[];line_y=[]
            for sid in sorted(set(lt)):
                keep=lt==sid;line_y.append(yt[keep][0]);line_pred.append(classes[probs[keep].mean(0).argmax()])
            rows.append(dict(checkpoint=name,representation=rep,train_lines=len(set(l)),test_lines=len(set(lt)),
                train_windows=len(x),test_windows=len(xt),window_balanced_accuracy=balanced_accuracy_score(yt,pred),
                line_balanced_accuracy=balanced_accuracy_score(line_y,line_pred),cluster_bootstrap_low=lo,
                cluster_bootstrap_high=hi,chance=.5,protocol='fixed C=1; saved train/test line split; no test tuning'))
            cm=confusion_matrix(yt,pred,labels=classes,normalize='true');ax=axes[ri,ci]
            ax.imshow(cm,vmin=0,vmax=1,cmap='Blues');ax.set(title=name+' '+rep,xticks=[0,1],yticks=[0,1],
                xticklabels=classes,yticklabels=classes,xlabel='Predicted',ylabel='Actual')
            for a,b in itertools.product(range(2),repeat=2):ax.text(b,a,f'{cm[a,b]:.2f}',ha='center',va='center')
    ctx.probe_metrics=pd.DataFrame(rows);table(ctx,ctx.probe_metrics,'independent_font_probes');figure(ctx,fig,'font_probe_confusion')
    print('Probe labels are manuscript identity. Page-separated splits avoid window-level train/test leakage; confidence intervals resample whole lines. Content, scan and writer can all predict manuscript identity.')


def blank_analysis(ctx):
    rows=[];head_rows=[]
    for name in ctx.inference_names:
        model,text,before=load_inference(ctx,name)
        for sid,f in ctx.features[name].items():
            r=ctx.records[sid];inc=f['include']
            rows.append(dict(checkpoint=name,sample_id=sid,split=r['split'],book=r['book'],windows=len(inc),
                included=int(inc.sum()),excluded=int((~inc).sum()),excluded_confidence=int((f['confidence']>=ctx.threshold).sum()),
                excluded_low_ink=int((f['ink']<ctx.min_ink).sum()),excluded_with_any_ink=int(((~inc)&(f['ink']>0)).sum()),
                legacy95_included=int((f['confidence']<.95).sum())))
            with torch.no_grad():logits=model.font_classifiers['local'](torch.tensor(f['features']['local'],device=ctx.device)).cpu()
            target=ctx.cfg.font_domain_names.split(',').index(r['book']);labels=torch.full((len(logits),),target,dtype=torch.long)
            ce=torch.nn.functional.cross_entropy(logits,labels,reduction='none').numpy();pred=logits.argmax(1).numpy()
            if inc.any():head_rows.append(dict(checkpoint=name,split=r['split'],book=r['book'],
                ce_sum=ce[inc].sum(),correct=int((pred[inc]==target).sum()),windows=int(inc.sum())))
        assert before==(digest_state(model),digest_state(text));del model,text;gc.collect()
    ctx.blank_rows=pd.DataFrame(rows)
    summary=ctx.blank_rows.groupby(['checkpoint','split','book']).sum(numeric_only=True).reset_index()
    summary['exclusion_fraction']=summary.excluded/summary.windows
    table(ctx,summary,'blank_window_counts')
    head=pd.DataFrame(head_rows).groupby(['checkpoint','split','book']).sum(numeric_only=True).reset_index()
    head['CE']=head.ce_sum/head.windows;head['accuracy']=head.correct/head.windows
    table(ctx,head,'frozen_adversarial_head_by_font')
    losses=[]
    for (name,split),g in head.groupby(['checkpoint','split']):
        losses.append(dict(checkpoint=name,split=split,window_weighted_CE=g.ce_sum.sum()/g.windows.sum(),
                           equal_domain_CE=g.CE.mean(),head_balanced_accuracy=g.accuracy.mean(),
                           actual_window_shares=json.dumps(dict(zip(g.book,(g.windows/g.windows.sum()).round(4))))))
    table(ctx,pd.DataFrame(losses),'domain_loss_weighting_audit')
    logged=[]
    for entry in ctx.history:
        for split in ('train','validation'):
            for book in ctx.cfg.font_domain_names.split(','):
                m=entry[split];logged.append(dict(epoch=entry['epoch'],split=split,book=book,
                    included=m.get('font_included_by_domain',{}).get(book),
                    excluded_blank=m.get('font_excluded_blank_by_domain',{}).get(book),
                    excluded_pad=m.get('font_excluded_pad_by_domain',{}).get(book)))
    logged=pd.DataFrame(logged);table(ctx,logged.query('epoch == 20'),'logged_final_domain_windows')
    fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    for book,g in logged.query('split == "train"').groupby('book'):
        axes[0].plot(g.epoch,g.included,label=book);axes[1].plot(g.epoch,g.excluded_blank,label=book)
        axes[2].plot(g.epoch,g.excluded_pad,label=book)
    for ax,title in zip(axes,['Included training windows','Excluded blank windows','Excluded batch PAD']):ax.set(title=title,xlabel='Epoch');ax.legend()
    figure(ctx,fig,'logged_domain_balance')
    # Highest-ink excluded windows are risk cases, not automatically false exclusions.
    choices=[]
    for sid,f in ctx.features['best'].items():
        for i in np.flatnonzero(~f['include']):
            choices.append((int(f['ink'][i]),sid,int(i)))
    selected=[]
    for book in ctx.cfg.font_domain_names.split(','):
        selected.extend(sorted([v for v in choices if ctx.records[v[1]]['book']==book],reverse=True)[:6])
    fig,axes=plt.subplots(max(1,math.ceil(len(selected)/6)),6,figsize=(15,5),squeeze=False,constrained_layout=True)
    component_rows=[]
    for ax,(ink,sid,i) in zip(axes.flat,selected):
        f=ctx.features['best'][sid];c=ctx.cfg
        image,_,_=prepare_image(require_local(f['path']),(c.image_height,c.image_width),c.grayscale,c.crop,
            preserve_aspect_ratio=c.preserve_aspect_ratio,window_width=c.window_width,window_stride=c.window_stride,
            foreground_threshold=c.space_foreground_threshold,original_image_size=c.original_image_size)
        start=int(f['starts'][i]);left=max(0,start-c.window_width);right=min(image.width,start+2*c.window_width)
        crop=image.crop((left,0,right,image.height))
        ax.imshow(crop,cmap='gray',vmin=0,vmax=255)
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((start-left,0),c.window_width,image.height-1,fill=False,edgecolor='red',lw=1))
        gray=np.asarray(image.convert('L'),dtype=float)/255
        paper=float(np.median(np.concatenate((gray[0],gray[-1],gray[:,0],gray[:,-1]))))
        if abs(paper-.5)<.08:paper=float(np.median(gray))
        fg=abs(gray[:,start:start+c.window_width]-paper)>.18
        components,n_components=component_label(fg)
        sizes=np.bincount(components.ravel())[1:]
        ax.set_title(f"{ctx.records[sid]['book']} | ink={ink}\nbg={f['confidence'][i]:.3f}; excluded=red",fontsize=8);ax.axis('off')
        component_rows.append(dict(sample_id=sid,logical_window=i,ink=ink,background=float(f['confidence'][i]),
            components=n_components,largest_component_pixels=int(sizes.max()) if len(sizes) else 0,
            ink_touches_window_edge=bool(fg[:,0].any() or fg[:,-1].any()),
            assessment='visual risk screen only; dots/partial letters require manual review'))
    for ax in list(axes.flat)[len(selected):]:ax.axis('off')
    figure(ctx,fig,'excluded_window_contact_sheet');table(ctx,pd.DataFrame(component_rows),'exclusion_review_candidates')
    print('No manually reviewed character/dot annotations are available for these windows. Nonzero ink is a risk flag, not proof of an excluded letter. The contact sheet deliberately selects the highest-ink exclusions.')


def pixel_digest(path):
    with Image.open(require_local(path)) as im:
        a=np.asarray(im.convert('L'))
    return hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()


def controlled_pair(ctx,path,key,book,scope):
    with Image.open(require_local(path)) as source:im=source.convert('RGB')
    w,h=im.size;left=round(.2*w);right=round(.8*w)
    a=im.crop((0,0,right,h));b=ImageEnhance.Contrast(im.crop((left,0,w,h))).enhance(.9)
    folder=ctx.out/'controlled_pairs';folder.mkdir(exist_ok=True)
    pa=folder/(key+'_a.png');pb=folder/(key+'_b.png');a.save(pa);b.save(pb)
    masks=[]
    for side,size,bounds in [('a',a.size,(left,right)),('b',b.size,(0,right-left))]:
        m=np.zeros((size[1],size[0]),np.uint8);m[:,bounds[0]:bounds[1]]=255
        p=folder/(key+'_gt_'+side+'.png');Image.fromarray(m).save(p);masks.append(str(p))
    return dict(id=key,images=[str(pa),str(pb)],masks=masks,books=[book,book],scope=scope,
                label_source='known shared source-pixel intersection; synthetic crop/contrast control',
                split='test' if scope=='same_font_control' else 'unseen_manuscript_control',
                verified_negative=False,presumed_negative=False)


def alignment_catalog(ctx):
    pairs=[];test=[(sid,r) for sid,r in ctx.records.items() if r['split']=='test']
    for book in sorted({r['book'] for _,r in test}):
        for k,(sid,r) in enumerate([(s,r) for s,r in test if r['book']==book][:2]):
            pair=controlled_pair(ctx,r['image'],f'{book}_overlap_{k}',book,'same_font_control')
            pair['source_sample_id']=sid;pairs.append(pair)
    # Resolve copies by image pixels when the paired manifest is not local.
    identities={}
    for r in ctx.inventory[ctx.inventory.local_image].to_dict('records'):
        if local_file(r['image']):identities[pixel_digest(r['image'])]=r
    base=ctx.root/'DataSet/ArabicData2/alignedPairs'
    gt_inventory=[]
    for pa in sorted((base/'image1').glob('*.png')):
        files=[base/d/pa.name for d in ('image1','image2','mask1','mask2')]
        complete=all(local_file(p) for p in files)
        gt_inventory.append(dict(pair_id=pa.stem,fully_local=complete))
        if not complete:continue
        known=[identities.get(pixel_digest(p)) for p in files[:2]]
        books=[r['book'] if r else 'unknown' for r in known]
        scope=('same_font_supplied' if books[0]==books[1] and 'unknown' not in books else
               'cross_font_supplied' if 'unknown' not in books else 'unknown_font_supplied')
        splits=[r['split'] if r else 'unknown' for r in known]
        pairs.append(dict(id=pa.stem,images=list(map(str,files[:2])),masks=list(map(str,files[2:])),books=books,
                          scope=scope,split='test' if splits==['test','test'] else 'mixed_or_unverified_membership',
                          known_source_ids=[r['sample_id'] if r else None for r in known],
                          label_source='supplied masks; review provenance unavailable (manifest not local)',
                          verified_negative=False,presumed_negative=False))
    table(ctx,pd.DataFrame(gt_inventory).groupby('fully_local').size().rename('pairs').reset_index(),'paired_gt_availability')
    rng=np.random.default_rng(ctx.seed)
    for relation in ('same','cross'):
        candidates=[(a,b) for a,b in itertools.combinations(test,2) if (a[1]['book']==b[1]['book'])==(relation=='same')]
        if candidates:
            for i in rng.choice(len(candidates),min(12,len(candidates)),replace=False):
                a,b=candidates[i]
                pairs.append(dict(id=f'presumed_{relation}_{len(pairs):03d}',images=[a[1]['image'],b[1]['image']],
                    masks=[None,None],books=[a[1]['book'],b[1]['book']],scope=relation+'_font_presumed_negative',
                    split='local_test_subset',label_source='random distinct test lines; NOT reviewed unaligned pairs',
                    presumed_negative=True,verified_negative=False))
    # A distinct named manuscript is a domain-shift diagnostic, not a verified unseen typeface benchmark.
    candidate_dir=ctx.root/'DataSet/ArabicData/BookC/images'
    unseen=[p for p in sorted(candidate_dir.glob('*.png')) if local_file(p)][:2]
    for i,p in enumerate(unseen):
        if pixel_digest(p) not in identities:
            pairs.append(controlled_pair(ctx,p,f'BookC_unseen_{i}','BookC','unseen_manuscript_control'))
    ctx.pairs=pairs;save_json(ctx.out/'alignment_pair_manifest.json',pairs)
    print('Alignment catalog:',Counter(p['scope'] for p in pairs))
    print('Supplied pair manifest is cloud-only:',not local_file(base/'manifest.json'))
    print('Book C controls are an unseen manuscript domain; typeface identity and corpus-wide pixel independence are not fully verifiable against cloud-only training files.')


def alignment_evaluation(ctx):
    alignment_catalog(ctx);rows=[];ctx.predictions={};ctx.pair_features={}
    folder=ctx.out/'cosine_matrices';folder.mkdir(exist_ok=True)
    for name in ctx.inference_names:
        model,text,before=load_inference(ctx,name)
        cache={f['path']:f for f in ctx.features[name].values()}
        for pair in ctx.pairs:
            for path in pair['images']:
                if path not in cache:cache[path]=encode_image(ctx,model,path)
            lines=[cache[p] for p in pair['images']];ctx.pair_features[name,pair['id']]=lines
            for rep in REPS:
                # Only features, geometry, and fixed settings reach the image-image matcher.
                with torch.no_grad():
                    match=match_features(torch.tensor(lines[0]['features'][rep]),torch.tensor(lines[1]['features'][rep]),
                        lines[0]['physical'],lines[1]['physical'],**ctx.matcher)
                masks=[region_mask(match['regions'],s,lines[s]['geometry'],ctx.cfg.window_width,ctx.cfg.window_stride) for s in (0,1)]
                metrics=[score_mask(m,p) for m,p in zip(masks,pair['masks'])]
                available=all(m['status']=='available' for m in metrics)
                row=dict(checkpoint=name,pair_id=pair['id'],representation=rep,scope=pair['scope'],split=pair['split'],
                    accepted=bool(match['regions']),regions=len(match['regions']),gt_available=available,
                    presumed_negative=pair['presumed_negative'],coverage=float(np.mean([(m>0).mean() for m in masks])),
                    label_source=pair['label_source'])
                for source,key in [('iou','iou'),('dice','f1'),('precision','precision'),('recall','recall')]:
                    row[source]=np.mean([m[key] for m in metrics]) if available else np.nan
                rows.append(row);ctx.predictions[name,pair['id'],rep]=dict(match=match,masks=masks)
                np.savez_compressed(folder/f'{name}_{pair["id"]}_{rep}.npz',cosine=match['cosine'],rewards=match['rewards'])
                save_json(folder/f'{name}_{pair["id"]}_{rep}_paths.json',dict(regions=match['regions'],settings=match['settings']))
        assert before==(digest_state(model),digest_state(text));del model,text;gc.collect()
    ctx.alignment_rows=pd.DataFrame(rows)
    table(ctx,ctx.alignment_rows,'alignment_pair_metrics')
    gt=ctx.alignment_rows.query('gt_available')
    ctx.alignment_summary=gt.groupby(['checkpoint','scope','representation']).agg(pairs=('pair_id','size'),
                     iou=('iou','mean'),dice=('dice','mean'),precision=('precision','mean'),recall=('recall','mean')).reset_index()
    table(ctx,ctx.alignment_summary,'alignment_summary')
    neg=ctx.alignment_rows.query('presumed_negative').groupby(['checkpoint','scope','representation']).agg(
        pairs=('pair_id','size'),detections=('accepted','sum'),presumed_negative_detection_rate=('accepted','mean'),mean_coverage=('coverage','mean')).reset_index()
    ctx.negative_summary=neg;table(ctx,neg,'presumed_negative_detections')
    print('A detection on a presumed negative is NOT a verified false positive. No reviewed local unaligned-pair labels were found; true FPR is unavailable. Repeated lines across pairs also prevent treating pair counts as independent samples.')
    show=[]
    for scope,g in gt.query('checkpoint == "best" and representation == "fused"').groupby('scope'):
        show.extend([g.sort_values('iou').iloc[0].pair_id,g.sort_values('iou').iloc[-1].pair_id])
    for accepted in (True,False):
        g=ctx.alignment_rows.query('checkpoint == "best" and representation == "fused" and presumed_negative and accepted == @accepted')
        if len(g):show.append(g.iloc[0].pair_id)
    for pid in dict.fromkeys(show):plot_alignment_example(ctx,pid)


def plot_alignment_example(ctx,pid):
    pair=next(p for p in ctx.pairs if p['id']==pid);name='best'
    fig,axes=plt.subplots(3,3,figsize=(17,10),constrained_layout=True)
    for col,rep in enumerate(REPS):
        pred=ctx.predictions[name,pid,rep];match=pred['match']
        axes[0,col].imshow(match['cosine'],vmin=-1,vmax=1,cmap='viridis',aspect='auto')
        for region in match['regions']:
            i,j=zip(*region['pairs']);axes[0,col].plot(j,i,'.-',color='red',ms=2,lw=.7)
        r=ctx.alignment_rows.query('checkpoint == @name and pair_id == @pid and representation == @rep').iloc[0]
        axes[0,col].set(title=f'{rep}: {len(match["regions"])} routes; IoU={r.iou:.3f}',xlabel='B logical windows',ylabel='A logical windows')
        for side in (0,1):
            ax=axes[side+1,col]
            with Image.open(require_local(pair['images'][side])) as image:arr=np.array(image.convert('RGB'))
            mask=pred['masks'][side]>0;tint=arr.astype(float);tint[mask]=tint[mask]*.55+np.array([255,60,30])*.45
            ax.imshow(tint.astype(np.uint8),aspect='auto')
            if pair['masks'][side]:
                with Image.open(require_local(pair['masks'][side])) as gt:gtarr=np.asarray(gt.convert('L'))>=128
                ax.imshow(np.ma.masked_where(~gtarr,gtarr),cmap='Greens',alpha=.25,aspect='auto',vmin=0,vmax=1)
            ax.set(title=('A' if side==0 else 'B')+': red prediction; green GT if available');ax.axis('off')
    fig.suptitle(pid+' | '+pair['scope']+' | '+pair['split']+'\n'+pair['label_source'],fontsize=10)
    figure(ctx,fig,'alignment_example_'+pid)


def conclusions(ctx):
    from IPython.display import display, Markdown
    best=ctx.checkpoints['best'];latest=ctx.checkpoints['latest']
    probe=ctx.probe_metrics.query('checkpoint == "best"')
    minimum=probe.window_balanced_accuracy.min()
    availability_note=('Both checkpoints were evaluated with frozen weights.' if 'latest' in ctx.inference_names else
        'Only BEST weights were evaluated. Latest-epoch loss values below are historical logs; latest features were not recomputed because its checkpoint is not local.')
    letter=ctx.letter_metrics.query('checkpoint == "best" and split == "test"').pivot(index='representation',columns='category',values='cosine_mean')
    if {'same_letter_cross_font','different_letter_cross_font'}<=set(letter):
        letter['cross_font_letter_gap']=letter.same_letter_cross_font-letter.different_letter_cross_font
    table(ctx,letter.reset_index(),'letter_gap_summary')
    ranked=ctx.alignment_summary.query('checkpoint == "best"').sort_values(['scope','iou'],ascending=[True,False])
    winner_rows=[]
    for scope,g in ranked.groupby('scope'):
        maximum=float(g.iou.max())
        tied=g[np.isclose(g.iou,maximum)]
        winner_rows.append(dict(scope=scope,representation=("no positive-mask recovery (all tied at zero)" if maximum==0 else ", ".join(tied.representation)),iou=maximum,pairs=int(g.iloc[0]['pairs'])))
    winners=pd.DataFrame(winner_rows)
    table(ctx,winners,'best_representation_by_available_task')
    gaps=letter.get('cross_font_letter_gap',pd.Series(dtype=float)).to_dict()
    context=ctx.feature_metrics.query('checkpoint == "best" and representation == "context"').iloc[0]
    same=ctx.alignment_summary.query('checkpoint == "best" and scope == "same_font_control"').set_index('representation')
    supplied=ctx.alignment_summary.query('checkpoint == "best" and scope == "unknown_font_supplied"')
    ctx.conclusion_data=dict(training=ctx.training_findings,minimum_best_font_probe=float(minimum),shared_pseudo_letter_gaps=gaps,
        alignment_winners=winner_rows,context_test_cosine=float(context.mean_pair_cosine),
        shared_pseudo_reference_lines=len(ctx.refs),reviewed_character_labels=0,available_gt_pairs=sum(p['masks'][0] is not None and 'supplied' in p['scope'] for p in ctx.pairs),
        baseline_comparison='unavailable: no materialized matching non-adversarial checkpoint',
        raw_training_implementation='not verified against originating run; local source differs in threshold and balancing',
        inference_contract='image paths -> preprocessing -> CNN/Transformer/FUSED -> cosine matcher; no OCR/transcripts/GT in predictions')
    text=f'''### Findings and next experiment

{availability_note}

* **Training:** best epoch {best['epoch']} has validation total {best['metrics']['validation']['total_loss']:.4f}; latest epoch {latest['epoch']} has {latest['metrics']['validation']['total_loss']:.4f}. Latest positive train/validation gap is {ctx.training_findings['latest_positive_generalization_gap']:.4f}. The overall improvement is consistent with learning, with late validation fluctuation; augmented online train metrics do not by themselves prove or rule out overfitting. There are {ctx.training_findings['nonfinite_gradient_epochs']} logged epochs with nonfinite gradients. Gradient peaks and representation rank/variance plots should be read together: low rank is a screening signal, not proof of collapse.
* **Font invariance is not established.** The lowest independent best-checkpoint window font-probe balanced accuracy is {minimum:.1%}, versus 50% chance. Consult each representation and line-bootstrap interval rather than the co-trained head alone. Manuscript labels confound font, writer, scan, and text content. If a probe remains high, that representation still exposes domain information even when the adversarial head is near chance.
* **Character discrimination:** the same-letter/different-letter gaps use {len(ctx.refs)} shared best-FUSED DTW pseudo-reference lines. There are no reviewed window-character labels. Reference sharing prevents checkpoint-dependent relabeling but can favor the reference FUSED representation; these gaps do not establish OCR correctness or a causal improvement.
* **Representation choice:** LOCAL is the strongest observed alignment branch in the available geometry controls: same-font mean IoU is {same.loc['local','iou']:.3f}, versus FUSED {same.loc['fused','iou']:.3f} and CONTEXT {same.loc['context','iou']:.3f}. All three score zero IoU on both locally available supplied-mask pairs. Therefore there is **no validated real cross-font winner**. CONTEXT has average distinct-line cosine {context.mean_pair_cosine:.3f} and effective rank {context.effective_rank:.1f}/128: strong anisotropy with nonzero variance, not complete constant-vector collapse. Local/FUSED independent domain probes remain near-perfect.
* **Letter gaps:** shared pseudo-reference same-letter-minus-different-letter cross-font cosines are {gaps}. They are near zero or negative on only seven locally labeled test lines; these data do not demonstrate preserved cross-font letter discrimination.
* **Alignment:** the winner table identifies the highest observed IoU in each available task, under identical fixed image-only parameters. Same-font and Book C tasks are controlled overlapping crops, not independent real cross-font positives. Supplied-mask pairs are a tiny local subset with partly unavailable review/split provenance. Success and failure examples are descriptive. Neither broad cross-font generalization nor a verified unaligned-pair FPR can be concluded.
* **Baseline:** a matching original ArabicData2 non-adversarial checkpoint is not materialized locally. Cloud-only unrelated checkpoints and old aggregate cache reports are not a controlled baseline. We cannot attribute improvements to adversarial training from best/latest comparisons.
* **Balancing and blanks:** saved configuration requests 0.8 background confidence, at least 8 ink pixels, and equal domains. The training population is balanced by line count but included window counts differ. The local loss implementation instead hardcodes 0.95 and window-mean CE; its mismatch means the actual run's equal-domain weighting cannot be independently certified from this checkout. The contact sheet is a review queue for dots/partial strokes, not automatic labels.
* **Next:** first reconcile the source/config provenance and obtain a small, reviewed character/pair validation set. Prioritize an **auxiliary local DTW ablation** over immediate character-conditioned adversarial training: explicit local positive DTW weight is currently zero, the cross-font pseudo-letter gaps are nonpositive or negligible, and LOCAL retains more useful image alignment than CONTEXT on these controls. This is a diagnostic hypothesis, not evidence that the extra loss will solve the problem. Test a small validation-selected weight against a non-adversarial matched baseline, and monitor both same-font and cross-font masks. **Character-conditioned adversarial training** is a later hypothesis if domain probes remain high *within reliably labeled characters* after local discrimination is preserved. Conditioning now on uncertain DTW labels risks propagating alignment errors and content confounding. These are proposed experiments, not architecture changes made here.

**Decision:** these local measurements do **not** justify saying that the architecture has solved cross-font alignment. Pick a representation by the task-specific measured table; the limited annotated cohort does not support a universal winner or causal architecture claim.
'''
    display(Markdown(text));(ctx.out/'conclusions.txt').write_text(text)
    save_json(ctx.out/'summary.json',ctx.conclusion_data)


def verify(ctx):
    after={path:digest_file(path) for path in ctx.hashes_before}
    assert after==ctx.hashes_before,'Checkpoint bytes changed'
    assert subprocess.check_output(['git','branch','--show-current'],cwd=ctx.root,text=True).strip()==ctx.branch
    branch_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ctx.root,text=True).strip()
    assert branch_head==ctx.commit,'HEAD changed'
    save_json(ctx.out/'integrity.json',dict(checkpoint_hashes_before=ctx.hashes_before,checkpoint_hashes_after=after,
        state_checks=ctx.state_verifications,training_steps=0,network_operations=0,dependencies_installed=0,
        branch=ctx.branch,commit_before=ctx.commit,commit_after=branch_head,
        inference_checkpoints=ctx.inference_names,
        skipped_checkpoints=[name for name in ('best','latest') if name not in ctx.inference_names]))
    save_json(ctx.out/'shared_character_references.json',ctx.refs)
    print('Verified unchanged checkpoint files, model/text states, branch and HEAD. No training, model/dependency download, commit or push performed.')
    print('Analysis artifacts:',ctx.out)


def objective_accounting(ctx):
    rows=[];components=[]
    for entry in ctx.history:
        for split in ('train','validation'):
            m=entry[split]
            terms=dict(positive=m['positive_dtw']*ctx.saved_config['positive_dtw_weight'],
                strong=m['strong_neg_loss']*ctx.saved_config['strong_negative_weight'],
                substitution=m['local_wrong_letter_loss']*ctx.saved_config['wrong_letter_weight'],
                order=m['order_loss']*ctx.saved_config['order_negative_weight'],
                font=m['font_loss']*ctx.saved_config['font_loss_weight'] if split=='train' else 0.)
            total=sum(terms.values());components.append(dict(epoch=entry['epoch'],split=split,**terms))
            rows.append(dict(epoch=entry['epoch'],split=split,logged_total=m['total_loss'],reconstructed_total=total,
                             absolute_residual=abs(total-m['total_loss']),font_in_selection_objective=split=='train'))
    result=pd.DataFrame(rows)
    assert result.absolute_residual.max()<1e-6
    table(ctx,result.groupby('split').agg(epochs=('epoch','size'),max_absolute_residual=('absolute_residual','max'),
          font_term_included=('font_in_selection_objective','first')).reset_index(),'objective_accounting')
    fig,axes=plt.subplots(1,2,figsize=(14,4),constrained_layout=True)
    frame=pd.DataFrame(components)
    for ax,split in zip(axes,('train','validation')):
        g=frame.query('split == @split')
        ax.stackplot(g.epoch,*[g[k] for k in ('positive','strong','substitution','order','font')],
            labels=['positive DTW','weighted strong negatives','weighted substitutions','weighted order','weighted font CE'])
        ax.set(title=split+' — exact objective decomposition',xlabel='Epoch',ylabel='Loss');ax.legend(fontsize=7)
    figure(ctx,fig,'objective_decomposition')
    minimum=min((r['validation']['positive_dtw'],r['epoch']) for r in ctx.history)
    print('Validation-positive-only optimum:',minimum[1],'with positive DTW',minimum[0])
    print('Saved combined-objective best epoch:',ctx.checkpoints['best']['epoch'])
    print('Train total includes 0.1 × head CE; validation selection total excludes it. Typed-negative terms remain active despite legacy negative_dtw_weight=0.')


def explain_results(ctx):
    """A short reading guide built from the current run, not historical constants."""
    from IPython.display import display, Markdown
    probe=ctx.probe_metrics.query('checkpoint == "best"').set_index('representation')
    features=ctx.feature_metrics.query('checkpoint == "best"').set_index('representation')
    letters=ctx.letter_metrics.query('checkpoint == "best" and split == "test"').pivot(
        index='representation',columns='category',values='cosine_mean')
    controls=ctx.alignment_summary.query('checkpoint == "best" and scope == "same_font_control"').set_index('representation')
    lines={sid for sid,r in ctx.records.items() if r['split']=='test'}
    labelled=lines & set(ctx.refs)
    display(Markdown(f'''**The short answer:** the model can reduce its training loss, but its window descriptions still do not reliably support matching Arabic content across manuscripts. The Transformer makes many different windows look very similar. A separate classifier can still identify the manuscript from all three representations.

This fresh run uses **{len(lines)} local test images**, including **{len(labelled)} lines with automatic character references**. Those character references were inferred with DTW, not checked by a human. {'Both checkpoints were evaluated.' if 'latest' in ctx.inference_names else 'Only the best checkpoint was evaluated; latest-epoch losses are read from training history because its weights are not local.'}

**What the three names mean:** LOCAL describes a narrow image window using the CNN. CONTEXT updates that description using the surrounding line through the Transformer. FUSED combines the two. We want the description to retain the Arabic content while becoming less sensitive to writing style.

**1. Is training working?** Loss decreases and no nonfinite gradients were logged. That shows numerical learning, not proven alignment success. Loss is not an accuracy percentage. Training total includes the font-classification term while validation total excludes it, so their total curves are not directly comparable. These curves do not establish ordinary overfitting as the main failure.

**2. Can the features distinguish letters across styles?** In the next table, we want the same-letter column to be higher than the different-letter column. Nearly equal values mean the correct letter does not stand out. These are warnings from automatic labels, not reviewed character accuracy.'''))
    readable=[]
    for rep in REPS:
        same=letters.loc[rep].get('same_letter_cross_font',np.nan) if rep in letters.index else np.nan
        different=letters.loc[rep].get('different_letter_cross_font',np.nan) if rep in letters.index else np.nan
        readable.append(dict(representation=rep.upper(),same_letter_across_fonts=same,
            different_letters_across_fonts=different,
            independent_manuscript_accuracy=probe.loc[rep,'window_balanced_accuracy'],
            same_font_crop_IoU=controls.loc[rep,'iou'] if rep in controls.index else np.nan))
    table(ctx,pd.DataFrame(readable),'plain_language_scorecard')
    display(Markdown(f'''**3. Did the model forget the manuscript?** The independent classifier scores above are accuracies: with two balanced manuscripts, chance is **50%**. High accuracy means manuscript information is still recoverable. This is not OCR or alignment accuracy. A weak co-trained adversarial head does not prove that the information disappeared. Manuscript identity also includes writer, scan and content differences, so it is not a pure font measurement.

**4. Why do CONTEXT heatmaps look bright everywhere?** Its average similarity between windows from distinct test lines is **{features.loc['context','mean_pair_cosine']:.3f}**. That is a cosine similarity, not a success percentage. A useful matching matrix should have a bright route that stands out from darker alternatives. If most of the matrix is bright, many wrong correspondences look plausible. The background-corrected matcher can then reject all routes because none stands out. The features still vary; this is strong similarity/anisotropy, not proof that every vector is identical.

**5. What do the alignment pictures mean?** Red is the predicted region; green is the known or supplied region. IoU is their intersection divided by their union: **1 means perfect overlap, 0 means none**. LOCAL has the best average overlap on the available same-font crop controls, but these are constructed from one image and are easier than genuine cross-font pairs. Zero detections on unrelated-looking pairs is not useful if the model also misses the positive examples. The two supplied-mask pairs are too few, with incomplete font/split provenance, to establish general cross-font accuracy.

**What I would do next:** reconcile the saved 0.8/balancing settings with the older local loss implementation; obtain a small reviewed validation set; then test a small auxiliary LOCAL DTW loss against a matched baseline. Character-conditioned adversarial training should wait until the character labels are reliable. No architecture or weights were changed here.

**What we cannot conclude:** the missing non-adversarial baseline prevents attributing improvements to adversarial training. An untuned matcher and uncertain character references also prevent isolating a single architectural cause. The evidence shows an unresolved alignment problem, not a validated cross-font solution.'''))

"""Run new inference notebooks against original authorized artifacts. No fitting or patient export."""
import argparse, json, os, sys, tempfile, shutil, hashlib, traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--drive-root',type=Path,default=Path('/content/drive/MyDrive')); p.add_argument('--report',type=Path,required=True); p.add_argument('--moment-device',choices=['cpu','cuda'],default='cpu'); args=p.parse_args()
    r={'status':'REVIEW_REQUIRED','training_executed':False,'patient_records_exported':False,'tolerance':1e-5,'notebooks':{},'models':{},'moment_device':args.moment_device}
    try:
        import numpy as np, pandas as pd, torch, nbformat
        from nbclient import NotebookClient
        from src.inference.runtime import REG,verify,load_preprocessing,load_v4,predict_v4,CLASSES
        from src.inference.clinical import encode_clinical_events
        from src.inference.comparators import predict_transformers,predict_pooled,predict_strats,predict_moment
        d=args.drive_root; b=d/'MIMIC_IV_Colab_Project/reports/paper_final/corrective_development_20261027T173952_080332Z'; e=d/'16_transformer_xai_extension'; t=d/'paper2_complete_test_extension'; v=d/'MIMIC_A100_Training_Outputs'; prep=b/'combined_train_preprocessing_20261027T192043_789325Z'; log=b/'pooled_logistic_development_20261027T195128_893502Z'; xgb=b/'matched_baseline_contract_R229_20261031T203810_368811Z/xgboost_refit_v1'; pre=e/'04_pretrained_transformers'; pub=pre/'public_checkpoints/MOMENT_1_small'/REG['moment_revision']; archive=pre/'CELL_023A_weight_verification/archived_package/momentfm'
        r['torch_version']=str(torch.__version__); torch.set_num_threads(1)
        with tempfile.TemporaryDirectory(prefix='icu_acceptance_') as tmp:
            a=Path(tmp)/'artifacts'; a.mkdir(); (a/'moment_public').mkdir()
            def link(name,src,digest):
                src=verify(src,digest); (a/name).symlink_to(src.resolve())
            link('train_vocabularies.json',prep/'train_vocabularies.json',REG['vocabulary_sha256']); link('train_numeric_normalization.csv',prep/'train_numeric_normalization.csv',REG['normalization_sha256']); link('summary_scaler.npz',log/'summary_scaler.npz',REG['scaler_sha256']); link('selected_logistic_coefficients.npz',log/'selected_logistic_coefficients.npz',REG['logistic_sha256'])
            candidates=[v/'CELL_027_STRATS_clinical_adapter/train_variable_dictionary.csv',t/'final_recovered_artifacts/recovered_artifacts/MIMIC_A100_Training_Outputs/CELL_027_STRATS_clinical_adapter/train_variable_dictionary.csv']
            dictionary=next((f for f in candidates if f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==REG['strats_dictionary_sha256']),None)
            if dictionary is None: raise FileNotFoundError('Verified STraTS dictionary not at either recorded location')
            link('train_variable_dictionary.csv',dictionary,REG['strats_dictionary_sha256'])
            frozen=json.loads((v/'07_V4_transformer_improvement/CELL_065_067_confirmation/selected_v4_architecture.json').read_text()); vm={int(c['seed']):Path(c['path']) for c in frozen['checkpoint_records']}
            original=json.loads((b/'secondary_test_contract_20261027T204159_040609Z/secondary_test_evaluation_contract.json').read_text()); om={int(c['seed']):Path(c['checkpoint']) for c in original['frozen_models']['transformer_checkpoints']}
            for s in (2026,2027,2028):
                k=str(s); link(f'v4_{s}.pt',vm[s],REG['v4_checkpoints'][k]); link(f'original_{s}.pt',om[s],REG['transformer_checkpoints']['Original Transformer'][k]); link(f'standard_{s}.pt',e/f'03_baseline_transformers/B01_training_runs/B01/seed_{s}/selected_model.pt',REG['transformer_checkpoints']['Standard Transformer'][k]); link(f'strats_{s}.pt',t/f'checkpoints/B03/seed_{s}/selected_model.pt',REG['strats_checkpoints'][k]); link(f'xgboost_{s}.json',xgb/f'depth3_child1_seed{s}/model.json',REG['xgboost_checkpoints'][k])
                for exp in ('B02-A','B02-B','B02-C'): link(f'{exp}_{s}.pt',t/f'checkpoints/{exp}/seed_{s}/selected_model.pt',REG['moment_checkpoints'][exp][k])
            link('moment_public/model.safetensors',pub/'model.safetensors',REG['moment_backbone_sha256']); (a/'moment_public/config.json').symlink_to((pub/'config.json').resolve()); r['public_config_current_sha256']=hashlib.sha256((pub/'config.json').read_bytes()).hexdigest()
            package=Path(tmp)/'package'; shutil.copytree(archive,package/'momentfm',ignore=shutil.ignore_patterns('__pycache__','*.pyc')); r['archived_package_python_files']=len(list((package/'momentfm').rglob('*.py'))); sys.path.insert(0,str(package)); os.environ['PYTHONPATH']=str(package)+os.pathsep+str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''); os.environ['ICU_ARTIFACT_DIR']=str(a); os.environ['ICU_MOMENT_DEVICE']=args.moment_device; os.environ['OMP_NUM_THREADS']='1'
            u=ROOT/'evidence/usability'; voc,stats=load_preprocessing(a/'train_vocabularies.json',a/'train_numeric_normalization.csv'); inputs,_,_=encode_clinical_events(pd.read_csv(u/'synthetic_examples/U04C_verified_synthetic_events.csv'),VOCAB=voc,STATS=stats)
            with np.load(u/'synthetic_examples/U04C_synthetic_encoded_inputs.npz',allow_pickle=False) as f:
                r['encoder_exact']=set(inputs)==set(f.files) and all(np.array_equal(inputs[k].numpy(),f[k]) for k in f.files)
            assert r['encoder_exact']; ref=pd.read_csv(u/'results/nine_model_predictions.csv').set_index('Model')
            groups=[('V4',lambda:{'V4 Transformer':predict_v4(load_v4({s:a/f'v4_{s}.pt' for s in (2026,2027,2028)}),inputs)[0]}),('transformers',lambda:predict_transformers(inputs,a)),('pooled',lambda:predict_pooled(inputs,a)),('STraTS',lambda:predict_strats(inputs,a)),('MOMENT',lambda:predict_moment(inputs,a,device=args.moment_device))]
            for name,run in groups:
                try:
                    for model,prob in run().items():
                        q=ref.loc[model,CLASSES].to_numpy(float); err=float(np.max(np.abs(prob-q))); passed=bool(np.isfinite(prob).all() and np.isclose(prob.sum(),1,atol=1e-6,rtol=0) and err<=1e-5 and prob.argmax()==q.argmax()); r['models'][model]={'max_probability_error':err,'pass':passed}; print(model,'PASS' if passed else 'REVIEW',err,flush=True)
                except Exception as exc: r.setdefault('group_errors',{})[name]=type(exc).__name__; print(name,'FAILED',type(exc).__name__,str(exc),flush=True)
            for n in sorted((ROOT/'notebooks').glob('0*.ipynb')):
                try:
                    nb=nbformat.read(n,as_version=4); NotebookClient(nb,timeout=1200,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute(); r['notebooks'][n.name]='PASS'; print(n.name,'PASS',flush=True)
                except Exception as exc: r['notebooks'][n.name]=type(exc).__name__; print(n.name,'FAILED',type(exc).__name__,flush=True)
            if len(r['models'])==9 and all(x['pass'] for x in r['models'].values()) and len(r['notebooks'])==3 and all(x=='PASS' for x in r['notebooks'].values()): r['status']='PASS'
    except Exception as exc:
        r['error_type']=type(exc).__name__; print('Acceptance stopped:',type(exc).__name__,str(exc),flush=True)
    finally:
        args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(r,indent=2)+'\n'); print('FINAL STATUS:',r['status']); print('Report:',args.report)
    return 0 if r['status']=='PASS' else 1
if __name__=='__main__': raise SystemExit(main())

"""Run the ImpAcq 8.9f analyses from any working directory."""
import argparse
import os
import sys
from pathlib import Path
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
from analysis import records, behavior, figures

ROOT = Path(__file__).resolve().parent


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument('--tables',action='store_true',help='Only behavior, questionnaire, motion and archived EDA summaries')
    mode.add_argument('--project-mni',action='store_true',help='Reproject task BOLD onto the released MNI support with FSL')
    args = arg.parse_args()
    data = ROOT/'data'
    out = ROOT/'results'/('tables' if args.tables else 'projected' if args.project_mni else 'full')
    if not args.tables and not (data/'scans.tsv').is_file():
        arg.error('Masked recordings absent. Use --tables for the tabular analysis or obtain the completed dataset.')
    print('Reading the coded participant records',flush=True)
    persons, scans, trials, scores = records.load(data,out,args.tables)
    metrics, e = behavior.analyze(data,out,trials,scores)
    if not args.tables:
        from analysis import imaging, regional, connectivity
        spaces, rest = imaging.extract(data,out,persons,scans,trials,args.project_mni)
        for space,(names,y) in spaces.items():
            print('Regional models and exact permutations in '+space,flush=True)
            regional.fit(out/space,trials,names,y,metrics,e,scores)
        regional.tables(data,out)
        connectivity.analyze(data,out,trials,*spaces['native'],rest)
    figures.draw(data,out,args.tables,args.project_mni)
    print('Results written to',out)


if __name__ == '__main__':
    main()

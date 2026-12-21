"""Execute Phase 2 from the repository root."""
import argparse
from data import OUT, gate, read

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['gate','full','plots','all-budgets','all-budget-plots'])
    stage=parser.parse_args().stage
    if stage=='gate':
        print('Shared cutoff (basis points):',gate(),flush=True)
        return
    expanded=stage in ('all-budgets','all-budget-plots')
    if stage in ('full','all-budgets'):
        if not (OUT/'gate.json').exists(): gate()
        if read(OUT/'gate.json')['decision']=='go':
            from analysis import run
            run(expanded=expanded)
    from figures import render
    render(expanded=expanded)
    if read(OUT/'gate.json')['decision']=='go':
        from verify import verify
        verify(expanded=expanded)

if __name__=='__main__':main()

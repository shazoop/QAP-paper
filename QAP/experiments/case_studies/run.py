"""Staged entry point."""
import argparse
from importlib import import_module

STAGES={
    'audit':[('screen','audit')],
    'screen':[('discover','screen'),('evidence','evidence')],
    'development':[('capture','development')],
    'lock':[('lock','lock')],
    'evaluate':[('evaluate','evaluate'),('summarize','summarize'),('checks','checks')],
    'matched':[('matched','freeze'),('matched','evaluate')],
}
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=STAGES)
    for module,entry in STAGES[parser.parse_args().stage]:
        getattr(import_module(module),entry)()

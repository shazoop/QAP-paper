"""Fit the locked training path and score it after every feature catalog is complete."""
import torch
from common import LAYERS
from collect import collect
from publish import publish
from report import catalogs, main as report
from router import fit
from evaluate import freeze, evaluate


def main():
    publish()
    catalogs()
    torch.set_float32_matmul_precision('highest')
    for layer in LAYERS:fit(layer)
    freeze()
    collect(['test'])
    evaluate()
    report()


if __name__=='__main__':main()

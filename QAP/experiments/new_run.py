"""Prepare a separate working copy with fixed inputs and fresh experiment outputs."""
import argparse
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SKIP = shutil.ignore_patterns('__pycache__', '*.pyc', '*:Zone.Identifier', '.pytest_cache')


def prepare(destination):
    project = destination.resolve()
    if project.is_relative_to(ROOT.parent):
        raise ValueError("Choose a new directory outside the source tree")
    project.mkdir(parents=True, exist_ok=False)
    target = project / 'QAP'
    target.mkdir()
    # Copy the source and portable exhibit inputs. Keep new model runs separate
    # from both the published measurements and the manuscript reference.
    for name in ('src', 'paper_figures', 'data_notices'):
        if (ROOT/name).is_dir():
            shutil.copytree(ROOT/name, target/name, ignore=SKIP)
    for name in ('requirements.txt', 'STARTING_FILES.json', 'README.md', 'REPRODUCE.md', 'DATA.md'):
        if (ROOT/name).is_file():
            shutil.copy2(ROOT/name, target/name)
    reference = ROOT.parent / 'QAP_overleaf_project'
    if reference.is_dir():
        shutil.copytree(reference, project/reference.name, ignore=SKIP)

    def omit_outputs(directory, names):
        skipped = SKIP(directory, names) | {'results'}
        if Path(directory).name == 'followups':
            skipped.update(name for name in names if not name.endswith('.py'))
        return skipped

    experiments = target / 'experiments'
    shutil.copytree(ROOT/'experiments', experiments, ignore=omit_outputs)
    for directory in ('reconstruction', 'case_studies', 'generalization/followup',
                      'generalization', 'population_interventions',
                      'population_interventions/gemma', 'population_interventions/qwen7b'):
        (experiments/directory/'results').mkdir(parents=True, exist_ok=True)
    for item in ('reconstruction/results/manifest.json', 'reconstruction/results/windows.json.gz',
                 'generalization/results/gemma_inputs.json'):
        shutil.copy2(ROOT/'experiments'/item, experiments/item)

    # The original 1.5B comparison includes the hashes of compressed files.
    # Keep it independent of freshly trained 1.5B runs and their new checksums.
    shutil.copytree(ROOT/'experiments/generalization/results/qwen',
                    target/'runs/phase6/reference', ignore=SKIP)
    print(f'Prepared {target}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    prepare(parser.parse_args().destination)

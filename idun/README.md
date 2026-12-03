# Running the experiments on IDUN

[IDUN](https://www.hpc.ntnu.no/idun/) is NTNU's computing cluster ([documentation](https://www.hpc.ntnu.no/idun/documentation/)). A single run is no faster there than on a laptop: the time goes into the simulator, which runs on one core, and a GPU doesn't help. What IDUN gives is many runs at once. Each experiment here is one Slurm *job array* with one task per solver seed.

`run.slurm` runs `main.py` with the arguments given after it. In a job array, each task also gets `--solver-seed <task index>`, so the tasks of an array differ only in their seed. The script asks for 2 cores, 8 GB and 12 hours per task on the CPU partition (`CPUQ`). Any of these can be overridden on the `sbatch` command line, e.g. `sbatch --time=0-20:00:00 ...`.

## Setup (once)

**1. Log in.** From outside the NTNU network, connect to the NTNU VPN first.
```
ssh <username>@idun-login1.hpc.ntnu.no
```
The login nodes are for files, installing and submitting jobs. The runs go to the compute nodes through Slurm.

**2. Get the code**, with the MAR-AST submodule:
```
git clone --recurse-submodules https://github.com/EirikWJ/SimpleAST.git ~/adaptive-stress-testing
cd ~/adaptive-stress-testing
```
Neither home nor `/cluster/work/$USER` is backed up, so copy home the results you want to keep.

**3. Install uv and the dependencies** on the login node:
```
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv sync --frozen
```
uv installs to `~/.local/bin`, downloads Python 3.11 if needed, and keeps the packages in `.venv/` in the repo. The first sync takes a while, because PyTorch from PyPI includes CUDA libraries of several GB even though only the CPU is used.

**4. Set the Slurm account:**
```
sacctmgr show assoc where user=$USER format=account%25     # Your accounts
idun-slurm-quota                                           # CPU hours used and left this month
echo 'export SBATCH_ACCOUNT=<account>' >> ~/.bashrc && source ~/.bashrc
```

**5. Test in an interactive job** before submitting anything long. The `short` partition allows at most 20 minutes.
```
srun --account=$SBATCH_ACCOUNT --partition=short --cpus-per-task=2 --time=00:20:00 --pty bash
MPLBACKEND=Agg uv run --frozen python main.py --solver erl --level L1 --n 40 --no-plots
exit
```

## Updating the code

Commit and push locally, then on IDUN:
```
cd ~/adaptive-stress-testing
git pull
git submodule update --init
uv sync --frozen        # Only needed if uv.lock changed
```
A job reads the code when it starts, not when it's submitted. Don't pull while jobs are queued unless the change is meant for them.

## The experiments

Run every command from the repo root, after `mkdir -p logs`. Each `sbatch` line is one array of 10 runs (seeds 0–9) with a budget of 2000 episodes. `--job-name` only names the job in `squeue` and the log files.

**1. The solvers on L0, L1 and L2** (180 runs):
```bash
for L in L0 L1 L2; do
  sbatch --array=0-9 --job-name=erl-$L    idun/run.slurm --solver erl --level $L --n 2000
  sbatch --array=0-9 --job-name=serlg-$L  idun/run.slurm --solver erl --level $L --n 2000 --erl surrogate=generation
  sbatch --array=0-9 --job-name=ga-$L     idun/run.slurm --solver erl --level $L --n 2000 --erl use_sac=false
  sbatch --array=0-9 --job-name=sac-$L --time=0-20:00:00 idun/run.slurm --solver sac --level $L --n 2000
  sbatch --array=0-9 --job-name=random-$L idun/run.slurm --solver random --level $L --n 2000
  sbatch --array=0-9 --job-name=mcts-$L   idun/run.slurm --solver mcts --level $L --n 2000
done
```

**2. Ten more seeds on L1** (60 runs). These give the tests more power on the level that separates the solvers best.
```bash
sbatch --array=10-19 --job-name=erl-L1    idun/run.slurm --solver erl --level L1 --n 2000
sbatch --array=10-19 --job-name=serlg-L1  idun/run.slurm --solver erl --level L1 --n 2000 --erl surrogate=generation
sbatch --array=10-19 --job-name=ga-L1     idun/run.slurm --solver erl --level L1 --n 2000 --erl use_sac=false
sbatch --array=10-19 --job-name=sac-L1    idun/run.slurm --solver sac --level L1 --n 2000
sbatch --array=10-19 --job-name=random-L1 idun/run.slurm --solver random --level L1 --n 2000
sbatch --array=10-19 --job-name=mcts-L1   idun/run.slurm --solver mcts --level L1 --n 2000
```

**3. The solvers on Brage's simulator** (60 runs):
```bash
sbatch --array=0-9 --job-name=erl-brage    idun/run.slurm --sim brage --solver erl --n 2000
sbatch --array=0-9 --job-name=serlg-brage  idun/run.slurm --sim brage --solver erl --n 2000 --erl surrogate=generation
sbatch --array=0-9 --job-name=ga-brage     idun/run.slurm --sim brage --solver erl --n 2000 --erl use_sac=false
sbatch --array=0-9 --job-name=sac-brage    idun/run.slurm --sim brage --solver sac --n 2000
sbatch --array=0-9 --job-name=random-brage idun/run.slurm --sim brage --solver random --n 2000
sbatch --array=0-9 --job-name=mcts-brage   idun/run.slurm --sim brage --solver mcts --n 2000
```

**4. The surrogate's `real_every`**: R = 3 and R = 4 (60 runs; R = 2 is the default, from experiment 1):
```bash
for L in L0 L1 L2; do for R in 3 4; do
  sbatch --array=0-9 --job-name=serlg-re$R-$L idun/run.slurm --solver erl --level $L --n 2000 --erl surrogate=generation --erl real_every=$R
done; done
```

**5. MCTS settings**: c = 1, c = 32, and Laursen's settings (90 runs; the default c = 8, k = 0.5, α = 0.6 is from experiment 1):
```bash
for L in L0 L1 L2; do
  sbatch --array=0-9 --job-name=mcts-c1-$L      idun/run.slurm --solver mcts --level $L --n 2000 --mcts exploration_coefficient=1
  sbatch --array=0-9 --job-name=mcts-c32-$L     idun/run.slurm --solver mcts --level $L --n 2000 --mcts exploration_coefficient=32
  sbatch --array=0-9 --job-name=mcts-laursen-$L idun/run.slurm --solver mcts --level $L --n 2000 --mcts exploration_coefficient=1 --mcts expansion_coefficient=10 --mcts expansion_exponentioal=0.7
done
```

Typical runtimes per task:

| Level | Runtime |
|---|---|
| Brage | Minutes |
| L1 | Under 1 h |
| L2 | 1–1.5 h |
| L0, ERL variants | 3–7 h |
| L0, SAC | 6–8 h |

**Laursen's EA-MAST** is a single job per genotype, with 10 workers:
```bash
sbatch --cpus-per-task=10 --mem=8G --time=3-00:00:00 idun/run.slurm --evolve d --name ea_laursen_d   # Also s and z
sbatch --cpus-per-task=10 --mem=8G --time=3-00:00:00 idun/run.slurm --resume ea_laursen_d            # Continue after a time-out
```
Add `--mail-type=END,FAIL --mail-user=<email>` to `sbatch` to get an email when a job ends.

## Following the jobs

```bash
squeue -u $USER                                                    # Queued and running jobs
squeue -u $USER -h -t RUNNING | wc -l; squeue -u $USER -h -t PENDING | wc -l
sacct -X -S today -n --format=State | sort | uniq -c               # How many finished, failed, timed out
sacct -X -S today --format=JobID%22,JobName%30,State,Elapsed | grep -Ev "COMPLETED|RUNNING"   # The failed ones
tail -n 30 logs/<job name>_<array job id>_<task>.out                # A task's output
scancel <job id>                                                   # Stop a job or an array
```
Each task writes its results to `results/runs/<level>_<solver tag>_seed<task>_job<array job id>/` (Brage: `brage_...`). The solver tag includes any `--erl` or `--mcts` overrides, e.g. `L1_stangvik_local_erl-surrogate-generation_seed3_job26406992`. A task that hits the time limit keeps what it wrote so far, and its `summary.json` doesn't have status `finished`.

## Getting the results

From the repo root on your own machine, copy the folders of one array, or of several with a glob:
```
scp -r "<username>@idun-login1.hpc.ntnu.no:~/adaptive-stress-testing/results/runs/*_job26406992" results/runs/
```
Quote the remote path so the glob is expanded on IDUN. Bracket globs like `job2640160[01]` don't work from Windows, so use `*` instead. Then:
```
uv run python experiments/compare_solvers.py
uv run python main.py --replay --name <run folder>
```

## Acknowledging IDUN

IDUN asks any thesis, report or article that used its compute time to acknowledge it and cite: M. Själander, M. Jahre, G. Tufte and N. Reissmann, "EPIC: An Energy-Efficient, High-Performance GPGPU Computing Research Infrastructure", 2019, arXiv:1912.05848.

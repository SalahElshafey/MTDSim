# MTDSimTime

A time-based simulator used for evaluating Moving Target Defence (MTD) techniques.

> **This fork: state representation in MTDShield.** Branch `pilot/no-action-fix` holds the work of
> Salaheldin Elshafey (UWA, supervisor Dr Jin Hong) on how the inputs of the MTDShield DDQN
> controller affect its security effectiveness and reconfiguration behaviour. Start with the
> technical report and the sections below.

## Research work in this fork

| Where | What |
|---|---|
| [`reproduction/reports/technical_report/`](reproduction/reports/technical_report/) | The technical research report (LaTeX source and `MTDShield_technical_report.pdf`): defects found, corrections, verification, pilot design |
| [`mtdnetwork/mtdai/`](mtdnetwork/mtdai/) | The controller. `mtd_ai.py` lists the switchable corrections (`CORRECTIONS`); `observation.py` measures the eleven inputs for training and evaluation |
| [`mtdnetwork/operation/mtd_ai_training.py`](mtdnetwork/operation/mtd_ai_training.py), [`mtd_ai_operation.py`](mtdnetwork/operation/mtd_ai_operation.py) | Training and evaluation loops, with the corrections and the evaluation baselines |
| [`experiments/pilot/`](experiments/pilot/) | The pilot experiment: configuration (awaiting supervisor approval), runner, tests |
| [`reproduction/`](reproduction/) | Reproduction of the historical baseline: scripts, configurations, tests and the earlier investigation notes |
| [`docs/mtdshield_running_guide.md`](docs/mtdshield_running_guide.md) | Step-by-step guide to running the original and corrected code |

Every correction is off by default, so the simulator behaves exactly as the original unless a
correction is switched on. Check the installation with:

```
python -m pytest experiments/pilot/tests reproduction/tests -q
```

Branches: `pilot/no-action-fix` is this work; commit `5c0d8e5` is the historical MTDShield
reference; `main` holds Marc Labouchardiere's later work (APT attacker model) and is not the
original code.

## Getting Started:

1. Installing [conda](https://conda.io/projects/conda/en/latest/user-guide/install/index.html)
2. Creating conda environment
   - `conda env create -f environment.yml`
   - `conda config --add channels conda-forge`
3. Activating the environment
   - `conda activate mtdsimtime`
4. Updating the environment
   - `conda env update --name mtdsimtime --file environment.yml --prune`

## Features

1. Network graph generation
<p>
  <img alt="" src="output/network.png" width="1080"/>
</p>

2. Attack Operation

<p>
  <img alt="" src="output/attack_record.png" width="720"/>
</p>


3. MTD Operation

<p>
  <img alt="" src="output/mtd_record.png" width="755"/>
</p>


4. Snapshot

5. Evaluation based on MTTC


## System Architecture
The system uses the 3-layer HARM model to represent the network. This is a representation of the network, with the lowest levels on the bottom and the highest levels on the top:

| layer           | Description                                                                                                                              |
|-----------------|------------------------------------------------------------------------------------------------------------------------------------------|
| Network         | Made up of all the Hosts, connected in an Attack Graph, with exposed and un-exposed hosts that attackers will attempt to compromise      |
| Host            | Made up of several services (internal and external) in an Attack Graph.  The host is compromised when an internal service is compromised |
| Services        | An attack tree of vulnerabilities. A service is compromised when  the sum of the vulnerabilities exploited impact is above 7             |
| Vulnerabilities | Generated with a set Attack Complexity and Impact                                                                                        |

more info: [MTD parameter](https://github.com/MoeBuTa/MTDSimTime/blob/main/docs/manual/MTD%20Parameters.pdf)

## Documents

see [docs](https://github.com/MoeBuTa/MTDSimTime/blob/main/docs/) for all related documents.






## Setup the previous works only

switch to another branch (MTDSim / New-Attack-Method) or go directly to:

[MTDSim](https://github.com/Ccamm/MTDSim)

[MTDSimTze](https://github.com/tzewenlee99/MTDSimTze)



This was all run on Python 3.9.13 64 Bit. In the root directory in terminal, run the following commands in your virtual environment to setup the environment:

- Setup virtualenv
   - `python -m pip install virtualenv venv`
   - `python -m virtualenv venv`
- Activate environemnt
   - `source venv/bin/activate`
- Install dependencies
   - `python setup.py install`
   - `pip install -r requirements.txt`
- Run an example: The following is only an example of how the function can be made, reference the run.py file or use the –help command to understand the parameters.
   - For New-Attack-Method: 
     - `python batchrun.py`
   - For MTDSim: 
     - `python -m mtdnetwork.run -m IPShuffle -n 50 -e 10 -s 5 -l 3 results.json`

## MTDShield: reproduction and corrections

Two guides cover the MTDShield DDQN controller:

- [reproduction/README.md](reproduction/README.md) re-runs the original evaluation with the saved
  checkpoints, compares it with the stored results, and runs the old checkpoints greedily, with or
  without the corrections.
- [experiments/pilot/README.md](experiments/pilot/README.md) describes the corrections in
  `mtdnetwork/mtdai/mtd_ai.py` and the pilot that retrains the controller with them.

All corrections are off by default, so existing scripts behave exactly as before.

Step-by-step commands for running the original and the corrected code, and comparing them, are in
[docs/mtdshield_running_guide.md](docs/mtdshield_running_guide.md).

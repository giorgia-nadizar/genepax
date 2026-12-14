# Policy refinement

Reward-based refinement of a distilled CGP controller while keeping its graph fixed:

- `readout_cmaes.py`: resumable CMA-ES (and the existing ARS comparison mode).
- `readout_ars.py`: ARS updates, checkpoint helpers, and integration into DAgger.
- `readout_ppo.py`: PPO actor with trainable linear-readout offsets.
- `readout_scaling.py`: calibrated readout parameter scales.
"""Calibrate fixed readout search coordinates using observation-only action changes."""
import numpy as np


def calibrate(designs, readouts, directions, target_rms=.02):
    """Return diagonal raw-coefficient scales for unit Gaussian search noise.

    A design matrix contains CGP features and its intercept column. Use training
    observations only. Scale inversely with feature RMS, with a floor of one to
    avoid huge changes in rarely active features. Reduce the common scale until
    every action's pooled clipped-action RMS change is at most target_rms on the
    supplied calibration directions. This is a local calibration, not a bound
    on future CMA populations or trajectories.
    """
    if not np.isfinite(target_rms) or target_rms<=0:raise ValueError('Invalid target RMS')
    if len(designs)!=len(readouts) or not designs:raise ValueError('Missing designs')
    scales=[];offsets=np.cumsum([0]+[len(w) for w in readouts])
    if directions.ndim!=2 or directions.shape[1]!=offsets[-1]:raise ValueError('Direction shape mismatch')
    for design,weights in zip(designs,readouts):
        if design.ndim!=2 or design.shape[1]!=len(weights) or not np.isfinite(design).all():
            raise ValueError('Invalid feature design')
        rms=np.sqrt(np.mean(np.square(design.astype(np.float64)),axis=0))
        scales.append(target_rms/(np.sqrt(design.shape[1])*np.maximum(rms,1.)))
    scales=np.concatenate(scales)
    def errors(scale):
        result=[]
        for i,(design,weights) in enumerate(zip(designs,readouts)):
            baseline=design@weights
            delta=design@(directions[:,offsets[i]:offsets[i+1]]*scale[offsets[i]:offsets[i+1]]).T
            diff=np.clip(baseline[:,None]+delta,-1,1)-np.clip(baseline[:,None],-1,1)
            result.append(float(np.sqrt(np.mean(diff**2))))
        return result
    rms=errors(scales)
    for _ in range(20):
        if max(rms)<=target_rms:break
        scales*=.95*target_rms/max(rms)
        rms=errors(scales)
    if max(rms)>target_rms:raise RuntimeError('Could not calibrate action perturbations')
    return scales.astype(np.float32),dict(target_action_rms=target_rms,action_rms=rms,
        calibration_directions=len(directions),calibration_states=[len(x) for x in designs],
        scale_min=float(scales.min()),scale_max=float(scales.max()),feature_rms_floor=1.)

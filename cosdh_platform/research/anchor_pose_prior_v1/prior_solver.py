"""Fixed-correspondence MAP reference with optional shared XY bias.

No clean poses, error labels or condition-dependent parameters are accepted.
Uncertainty values are explicit modeling assumptions, not calibrated estimates.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Config:
    position_std_m: float = .2
    yaw_std_deg: float = .5
    feature_cell_m: float = .8
    receiver_quant_step_m: float = .01
    shared_bias_std_m: float = .4
    max_iterations: int = 30

    def variances(self):
        positive=(self.position_std_m,self.yaw_std_deg,self.feature_cell_m,self.receiver_quant_step_m)
        if not all(np.isfinite(x) and x>0 for x in positive) or not np.isfinite(self.shared_bias_std_m) or self.shared_bias_std_m<0 or self.max_iterations<1:
            raise ValueError('Finite positive uncertainty assumptions required')
        # Two independent uniform cell-coordinate errors plus receiver XY
        # quantization. This is a toy noise model, not measured anchor error.
        pair_variance=self.feature_cell_m**2/6+self.receiver_quant_step_m**2/12
        return pair_variance,np.array([self.position_std_m**2,self.position_std_m**2,np.deg2rad(self.yaw_std_deg)**2])


def rotation(angle):
    c,s=np.cos(angle),np.sin(angle)
    return np.array([[c,-s],[s,c]])


def corrected_transform(initial,origin_update):
    result=np.array(initial,dtype=float,copy=True)
    result[:2,:3]=rotation(origin_update[2])@result[:2,:3]
    result[:2,3]+=origin_update[:2]
    return result


def left_delta(initial,origin_update):
    """Convert source-origin translation update to original left-SE2 wire form."""
    angle=origin_update[2]
    translation=origin_update[:2]+initial[:2,3]-rotation(angle)@initial[:2,3]
    return np.array([translation[0],translation[1],angle])


def residual_jacobian(parameters,relative_source,target_minus_initial_origin):
    p=relative_source@rotation(parameters[2]).T
    predicted=p+parameters[:2]
    if len(parameters)==5:predicted=predicted+parameters[3:5]
    residual=predicted-target_minus_initial_origin
    j=np.zeros((len(p),2,len(parameters)),dtype=float)
    j[:,0,0]=1;j[:,1,1]=1;j[:,0,2]=-p[:,1];j[:,1,2]=p[:,0]
    if len(parameters)==5:j[:,0,3]=1;j[:,1,4]=1
    return residual.reshape(-1),j.reshape(-1,len(parameters))


def solve(source_xy,target_xy,initial,config=Config()):
    source=np.array(source_xy,dtype=float,copy=True);target=np.array(target_xy,dtype=float,copy=True)
    initial=np.array(initial,dtype=float,copy=True)
    if source.ndim!=2 or source.shape[1]!=2 or target.shape!=source.shape or len(source)<2 or initial.shape!=(4,4):
        raise ValueError('At least2 paired local XY points and4x4 estimated transform required')
    if not all(np.isfinite(x).all() for x in (source,target,initial)) or not np.allclose(initial[3],[0,0,0,1]):
        raise ValueError('Invalid finite inputs')
    variance,pose_variance=config.variances()
    dim=5 if config.shared_bias_std_m>0 else 3
    precision=1/np.concatenate([pose_variance,np.full(2,config.shared_bias_std_m**2)]) if dim==5 else 1/pose_variance
    local=source@initial[:2,:2].T;target_relative=target-initial[:2,3]
    z=np.zeros(dim)
    def objective(value):
        residual,_=residual_jacobian(value,local,target_relative)
        return .5*(float(residual@residual)/variance+float((value*precision)@value))
    initial_objective=objective(z);history=[initial_objective];termination='max_iterations'
    for _ in range(config.max_iterations):
        residual,j=residual_jacobian(z,local,target_relative)
        h=j.T@j/variance+np.diag(precision)
        gradient=j.T@residual/variance+precision*z
        step=-np.linalg.solve(h,gradient)
        if np.linalg.norm(step)<1e-9:termination='step_small';break
        value=history[-1];alpha=1.
        for _ in range(24):
            candidate=z+alpha*step;cost=objective(candidate)
            if cost<=value:
                z=candidate;history.append(cost);break
            alpha*=.5
        else:termination='no_further_descent';break
        if np.linalg.norm(alpha*step)<1e-9:termination='step_small';break
    residual,j=residual_jacobian(z,local,target_relative)
    h=j.T@j/variance+np.diag(precision)
    covariance=np.linalg.inv(h)
    if history[-1]>initial_objective+1e-10 or not np.isfinite(z).all():raise ArithmeticError('Invalid MAP result')
    return dict(origin_update=z[:3].tolist(),shared_bias_xy=z[3:5].tolist() if dim==5 else [0.,0.],
        left_delta=left_delta(initial,z[:3]).tolist(),
        initial_objective=initial_objective,final_objective=history[-1],objective_history=history,
        termination=termination,conditional_hessian_std=np.sqrt(np.diag(covariance)).tolist(),
        uncertainty_scope='Conditional curvature of an assumed fixed-match model. Not calibrated pose confidence; shared bias and translation are separated by priors, not identifiable from correspondences alone.')

"""Ruckig reference generator; this is not an actuator or feedback simulator."""
import os
import numpy as np
from ruckig import Ruckig,InputParameter,OutputParameter,Result

class ReferenceMotion:
    def __init__(self,initial,dt):
        self.generator=Ruckig(7,dt);self.input=InputParameter(7);self.output=OutputParameter(7)
        self.input.current_position=list(initial)
        self.input.current_velocity=[0.]*7;self.input.current_acceleration=[0.]*7
        self.input.target_position=list(initial)
        self.input.target_velocity=[0.]*7;self.input.target_acceleration=[0.]*7
        self.arm_limit=float(os.environ.get("B601_REFERENCE_LIMIT", ".2"))
        if not 0 < self.arm_limit <= 1:raise ValueError("Reference limit must be in (0,1]")
        self.input.max_velocity=[self.arm_limit]*6+[.016]
        self.input.max_acceleration=[self.arm_limit]*6+[.1]
        self.input.max_jerk=[float('inf')]*7

    def set_target(self,position):self.input.target_position=list(position)

    def update(self):
        result=self.generator.update(self.input,self.output)
        if result not in (Result.Working,Result.Finished):raise RuntimeError(f'Ruckig failed: {result}')
        p=np.array(self.output.new_position);v=np.array(self.output.new_velocity);a=np.array(self.output.new_acceleration)
        self.output.pass_to_input(self.input)
        return p,v,a

"""Ruckig reference generator; this is not an actuator or feedback simulator."""
import numpy as np
from ruckig import Ruckig,InputParameter,OutputParameter,Result

class ReferenceMotion:
    def __init__(self,initial,dt):
        self.generator=Ruckig(7,dt);self.input=InputParameter(7);self.output=OutputParameter(7)
        self.input.current_position=list(initial)
        self.input.current_velocity=[0.]*7;self.input.current_acceleration=[0.]*7
        self.input.target_position=list(initial)
        self.input.target_velocity=[0.]*7;self.input.target_acceleration=[0.]*7
        self.input.max_velocity=[.2]*6+[.016]
        self.input.max_acceleration=[.2]*6+[.1]
        self.input.max_jerk=[float('inf')]*7

    def set_target(self,position):self.input.target_position=list(position)

    def update(self):
        result=self.generator.update(self.input,self.output)
        if result not in (Result.Working,Result.Finished):raise RuntimeError(f'Ruckig failed: {result}')
        p=np.array(self.output.new_position);v=np.array(self.output.new_velocity);a=np.array(self.output.new_acceleration)
        self.output.pass_to_input(self.input)
        return p,v,a

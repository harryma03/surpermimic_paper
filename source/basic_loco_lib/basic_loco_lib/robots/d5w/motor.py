"""Original D5W's rated-torque clamp followed by its DC motor envelope."""
import torch
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import configclass


class D5wDCMotor(DCMotor):
    def _clip_effort(self, effort, joint_vel):
        # Support the Isaac Lab 3.0 GA names and the renamed actuator API.
        limit = self.actuator_effort_limit if hasattr(self, "actuator_effort_limit") else self.effort_limit
        speed = self.actuator_velocity_limit if hasattr(self, "actuator_velocity_limit") else self.velocity_limit
        stall = self._saturation_effort
        maximum_velocity = speed * (1.0 + limit / stall)
        velocity = joint_vel.clamp(min=-maximum_velocity, max=maximum_velocity)
        upper = torch.minimum(stall * (1.0 - velocity / speed), limit).clamp(min=0.0)
        lower = torch.maximum(stall * (-1.0 - velocity / speed), -limit).clamp(max=0.0)
        # The legacy rewards use the rated-clipped command before motor saturation.
        self.computed_effort = effort.clamp(min=-limit, max=limit)
        return torch.maximum(torch.minimum(self.computed_effort, upper), lower)


@configclass
class D5wDCMotorCfg(DCMotorCfg):
    class_type: type = D5wDCMotor

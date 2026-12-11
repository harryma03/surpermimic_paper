"""Command/terrain gates for the five WM posture rewards (metres, seconds)."""
import torch
FLAT_HEIGHT_RANGE = 0.03
COMMAND_EPS = 0.1
CONTACT_FORCE_THRESHOLD = 1.0
TIPTOE_DOWNWARD_SPEED_ALLOWANCE = 0.0  # m/s

def flat_ground(heights):
    return (heights.amax(-1)-heights.amin(-1)) < FLAT_HEIGHT_RANGE

def stand_still_penalty(q, q0, command, heights):
    # Twelve leg joints; all three commanded velocities must be near zero.
    gate = flat_ground(heights) & (command.abs() < COMMAND_EPS).all(-1)
    return (q-q0).abs().sum(-1)*gate

def foot_below_penalty(foot, thigh, command, heights):
    gate = flat_ground(heights) & (command[...,1].abs()<COMMAND_EPS) & (command[...,2].abs()<COMMAND_EPS)
    return (foot[...,:2]-thigh[...,:2]).abs().sum((-1,-2))*gate

def wheel_brake_penalty(speed, command):
    return speed.abs().sum(-1)*(command[...,0].abs()<COMMAND_EPS)

def stumble_penalty(forces):
    return (forces[...,:2].square().sum(-1).sqrt()>5*forces[...,2].abs()).any(-1).to(forces.dtype)

def tiptoe_penalty(previous_vertical_velocity, forces):
    contact = forces.square().sum(-1)>CONTACT_FORCE_THRESHOLD**2
    return ((-previous_vertical_velocity-TIPTOE_DOWNWARD_SPEED_ALLOWANCE).clamp(min=0).square()*contact).sum(-1)


def predicted_contact_penalties(forces, previous_vz, *, smooth):
    """Same force quantities as real rewards; sigmoid gates for BPTT only.

    Hard comparisons/any have zero gradients. Soft gates use a10% relative force-ratio margin for stumble
    and0.2N contact temperature for tiptoe. No extra contact-force
    threshold is added to the stumble criterion.
    """
    if not smooth:
        return stumble_penalty(forces),tiptoe_penalty(previous_vz,forces)
    force_sq=forces.square().sum(-1)
    magnitude=(force_sq+1.e-8).sqrt()
    nonzero=force_sq/(force_sq+1.e-6)
    contact=torch.sigmoid((magnitude-CONTACT_FORCE_THRESHOLD)/.2)*nonzero
    horizontal=(forces[...,:2].square().sum(-1)+1.e-8).sqrt()
    margin=horizontal-5*forces[...,2].abs()
    temperature=.1*(horizontal+5*forces[...,2].abs())+.001
    per_foot=torch.sigmoid(margin/temperature)*nonzero
    stumble=1-(1-per_foot).prod(-1)
    tiptoe=((-previous_vz-TIPTOE_DOWNWARD_SPEED_ALLOWANCE).clamp(min=0).square()*contact).sum(-1)
    return stumble,tiptoe

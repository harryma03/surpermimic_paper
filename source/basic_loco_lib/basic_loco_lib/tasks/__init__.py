##
# Register Gym environments.
##

from isaaclab_tasks.utils import import_packages

from basic_loco_lib.envs.basic.ppo.reference_task import register_task as register_basic_ppo_task
from basic_loco_lib.envs.basic.surpermimic.reference_task import register_task as register_basic_wm_task

from .d5w import register_tasks as register_d5w_tasks
from .titatit import register_tasks as register_titatit_tasks

# The blacklist is used to prevent importing configs from sub-packages
_BLACKLIST_PKGS = []
# Import all configs in this package
import_packages(__name__, _BLACKLIST_PKGS)

register_d5w_tasks()
register_titatit_tasks()

register_basic_ppo_task()
register_basic_wm_task()

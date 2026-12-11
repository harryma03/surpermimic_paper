"""Optional task-specific hooks for the velocity world-model launcher."""


class WmTaskLifecycle:
    """Default behavior for tasks using the shared train/play loop."""

    def validate_args(self, args, parser):
        if (args.init_from_flat or args.validate_steps or args.upgrade_from_checkpoint or args.smoke
                or args.only_positive_rewards is not None or args.eval_commands or args.velocity is not None):
            parser.error("These options require a WM task that implements the corresponding lifecycle hooks")

    def checkpoint_options(self, args, checkpoint, options):
        pass

    def smoke_options(self, args, checkpoint, options):
        pass

    def configure_env(self, args, cfg, checkpoint):
        pass

    def configure_model_env(self, cfg, agent):
        pass

    def prepare_wrapper_options(self, args, options):
        pass

    def use_wrapper(self, options):
        return True

    def validate_env(self, args, env):
        pass

    def prepare_learner_options(self, args, options):
        pass

    def initialize_learner(self, args, learner):
        pass

    def after_train(self, args, cfg, env, learner):
        pass

    def play_command(self, args, env, step):
        return "sampled"

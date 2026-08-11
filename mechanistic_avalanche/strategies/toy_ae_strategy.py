from typing import Callable, Optional, List, Union, Iterable
import torch

from torch.optim import Optimizer

from avalanche.benchmarks import CLExperience
from avalanche.training.plugins.evaluation import (
    default_evaluator,
)
from avalanche.training.plugins import (
    SupervisedPlugin,
    EvaluationPlugin,
)
from avalanche.training.templates import SupervisedTemplate

from ..models.old_toy_models import EncoderDecoderModel


class BaseToyStrategy(SupervisedTemplate):
    """
    Base class for toy strategies.
    This class is a subclass of the SupervisedTemplate class and
    implements the basic functionality for training and evaluating
    autoencoders in a continual learning setting.
    """
    
    def __init__(
        self,
        model: Union[EncoderDecoderModel, EncoderDecoderModel],
        optimizer: Optimizer,
        criterion: Callable,
        train_mb_size: int = 1,
        train_epochs: int = 1,
        eval_mb_size: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        plugins: Optional[List[SupervisedPlugin]] = None,
        evaluator: Union[
            EvaluationPlugin, Callable[[], EvaluationPlugin]
        ] = default_evaluator,
        eval_every=-1,
        **base_kwargs
    ):
        super().__init__(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            train_mb_size=train_mb_size,
            train_epochs=train_epochs,
            eval_mb_size=eval_mb_size,
            device=device,
            plugins=plugins,
            evaluator=evaluator,
            eval_every=eval_every,
            **base_kwargs
        )

    def criterion(self):
        """
        Compute the loss for the current minibatch.
        """
        output = self.mb_output
        target = self.mb_y
        importances = self.mbatch[-2]
        return self._criterion(output, target, importances)

    def forward(self):
        """
        Forward pass for the Toy Model.
        """
        return self.model(self.mb_x)
    
    def _train_exp(self, experience: CLExperience, eval_streams=None, **kwargs):
        """Training loop over a single Experience object.

        :param experience: CL experience information.
        :param eval_streams: list of streams for evaluation.
            If None: use the training experience for evaluation.
            Use [] if you do not want to evaluate during training.
        :param kwargs: custom arguments.
        """
        if eval_streams is None:
            eval_streams = [experience]
        for i, exp in enumerate(eval_streams):
            if not isinstance(exp, Iterable):
                eval_streams[i] = [exp]
        # for _ in range(self.train_epochs):
        self._before_training_epoch(**kwargs)

        # if self._stop_training:  # Early stopping
        #     self._stop_training = False
        #     break

        self.training_epoch(**kwargs)
        self._after_training_epoch(**kwargs)
    
    def training_epoch(self, **kwargs):
        """Training epoch.

        :param kwargs:
        :return:
        """
        for self.mbatch in self.dataloader:
            for _ in range(self.train_epochs):
                if self._stop_training:
                    break

                self._unpack_minibatch()
                self._before_training_iteration(**kwargs)

                self.optimizer.zero_grad()
                self.loss = self._make_empty_loss()

                # Forward
                self._before_forward(**kwargs)
                self.mb_output = self.forward()
                self._after_forward(**kwargs)

                # Loss & Backward
                self.loss += self.criterion()

                self._before_backward(**kwargs)
                self.backward()
                self._after_backward(**kwargs)

                # Optimization step
                self._before_update(**kwargs)
                self.optimizer_step()
                self._after_update(**kwargs)

                self._after_training_iteration(**kwargs)
    
    
__all__ = [
    "BaseToyStrategy",
]
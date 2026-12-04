"""Base class for numpyro models."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import dill as pickle
import optax
from cyclopts import Parameter
from jax import Array, random
from numpyro.infer import ELBO, MCMC, NUTS, SVI, Predictive, Trace_ELBO, initialization
from numpyro.infer.autoguide import AutoGuide, AutoNormal
from pydantic import BaseModel

from march_madness.log import logger
from march_madness.settings import OUTPUT_DIR

type Inference = Literal["mcmc", "svi"]
type ChainMethod = Literal["parallel", "sequential", "vectorized"]

type Samples = dict[str, Array]
type ModelCallable = Callable[..., Any]
type GuideFactory = Callable[[ModelCallable], AutoGuide]


@dataclass(frozen=True)
class SviFit:
    guide: AutoGuide
    params: dict[str, Any]
    losses: Array
    model_kwargs: dict[str, Any]

    # Useful for resuming optimization. Not needed just to draw samples.
    state: Any


@dataclass(frozen=True)
class McmcFit:
    # Arrays have leading dimensions (chain, draw, ...).
    samples_by_chain: Samples
    extra_fields: dict[str, Array]
    model_kwargs: dict[str, Any]


class Diagnostics(BaseModel):
    svi_losses: list[float] | None = None
    final_elbo: float | None = None


class SavePayload(BaseModel):
    samples: dict[str, Any]
    diagnostics: Diagnostics | None = None


@Parameter(name="*")
class McmcParams(BaseModel):
    num_warmup: int = 1_000
    num_chains: int = 4
    chain_method: ChainMethod = "sequential"


@Parameter(name="*")
class SviParams(BaseModel):
    learning_rate: float = 0.05
    num_steps: int = 25_000


@dataclass
class PosteriorArtifact:
    samples: dict[str, Array]
    model_params: dict[str, Array]
    model_config: dict[str, Any]


class NumpyroModel(ABC):
    """Base class for numpyro probabilistic models."""

    name: ClassVar[str]

    def __init__(
        self,
    ) -> None:
        self.fit_result: McmcFit | SviFit | None = None

    @abstractmethod
    def model(self, data: Any, **kwargs) -> None: ...

    def make_guide(self) -> AutoGuide:
        return AutoNormal(
            self.model,
            init_loc_fn=self.make_init_strategy(),
        )

    def make_optimizer(self, *, num_steps: int) -> optax.GradientTransformation:
        schedule = optax.linear_onecycle_schedule(
            peak_value=0.05,
            transition_steps=num_steps,
        )
        return optax.adam(schedule)

    def make_loss(self) -> ELBO:
        return Trace_ELBO()

    def make_init_strategy(self) -> Callable[..., Any]:
        return initialization.init_to_median(num_samples=100)

    def make_kernel(self, **kwargs) -> NUTS:
        return NUTS(
            self.model,
            init_strategy=self.make_init_strategy(),
            **kwargs,
        )

    def fit_mcmc(
        self,
        data: Any,
        *,
        rng_key: Array,
        num_warmup: int = 1_000,
        num_chains: int = 4,
        num_samples: int = 1_000,
        chain_method: ChainMethod = "sequential",
        progress_bar: bool = True,
        print_summary: bool = True,
        model_kwargs: Mapping[str, Any] | None = None,
        kernel_kwargs: Mapping[str, Any] | None = None,
        extra_fields: tuple[str, ...] = ("diverging"),
        **kwargs,
    ) -> McmcFit:
        """Fit the model using Markov Chain Monte Carlo (MCMC)."""
        if num_warmup <= 0:
            raise ValueError("`num_warmup` must be positive.")
        if num_samples <= 0 or num_chains <= 0:
            raise ValueError("`num_samples` and `num_chains` must be positive.")

        kwargs = dict(model_kwargs or {})
        kernel = self.make_kernel(**dict(kernel_kwargs or {}))

        # The engine is local; we keep its fitted output retained below
        engine = MCMC(
            sampler=kernel,
            num_warmup=num_warmup,
            num_samples=num_samples,
            num_chains=num_chains,
            chain_method=chain_method,
            progress_bar=progress_bar,
        )
        engine.run(
            rng_key,
            data,
            extra_fields=extra_fields,
            **kwargs,
        )
        if print_summary:
            engine.print_summary()

        mcmc_fit = McmcFit(
            samples_by_chain=engine.get_samples(group_by_chain=True),
            extra_fields=engine.get_extra_fields(group_by_chain=True),
            model_kwargs=kwargs,
        )

        # Replace existing fitted state only after the run succeeds
        self.fit_result = mcmc_fit
        return mcmc_fit

    def fit_svi(
        self,
        data: Any,
        *,
        rng_key: Array,
        num_steps: int = 25_000,
        guide_factory: GuideFactory | None = None,
        optimizer: optax.GradientTransformation | None = None,
        loss: ELBO | None = None,
        progress_bar: bool = True,
        model_kwargs: Mapping[str, Any] | None = None,
        **kwargs,
    ) -> SviFit:
        """Fit the model using Stochastic Variational Inference (SVI)."""
        if num_steps <= 0:
            raise ValueError("`num_steps` must be positive.")

        kwargs = dict(model_kwargs or {})
        guide = self.make_guide() if guide_factory is None else guide_factory(self.model)
        optimizer = self.make_optimizer(num_steps=num_steps) if optimizer is None else optimizer
        loss = self.make_loss() if loss is None else loss

        # The engine is local; we keep its fitted output retained below
        engine = SVI(
            model=self.model,
            guide=guide,
            optim=optimizer,
            loss=loss,
        )
        result = engine.run(
            rng_key,
            num_steps,
            data,
            progress_bar=progress_bar,
            **kwargs,
        )

        svi_fit = SviFit(
            guide=guide,
            params=result.params,
            losses=result.losses,
            model_kwargs=kwargs,
            state=result.state,
        )

        # Replace existing fitted state only after the run succeeds
        self.fit_result = svi_fit
        return svi_fit

    def sample_posterior(
        self,
        *,
        rng_key: Array,
        num_samples: int = 1_000,
        data: Any,
    ) -> Samples:
        """Draw from the fitted SVI approximation without changing stored state."""
        fitted = self._require_fit()

        if not isinstance(fitted, SviFit):
            raise TypeError(
                "Posterior sampling is only supported for SVI fits. "
                "For MCMC, use `get_samples()` to retrieve collected draws."
            )
        if num_samples <= 0:
            raise ValueError("`num_samples` must be positive.")

        # Supply the fitting context when the guide needs model arguments
        # These samples are not automatically cached on the model instance.
        return fitted.guide.sample_posterior(
            rng_key=rng_key,
            params=fitted.params,
            data=data,
            sample_shape=(num_samples,),
            **fitted.model_kwargs,
        )

    def get_samples(self, *, group_by_chain: bool = True) -> Samples:
        """Retrieve samples from the fitted MCMC model."""
        fitted = self._require_fit()

        if not isinstance(fitted, McmcFit):
            raise TypeError(
                "Direct sample retrieval is not supported for SVI fits. "
                "For SVI, use `sample_posterior()` to generate draws."
            )

        if group_by_chain:
            return dict(fitted.samples_by_chain)

        return {name: values.reshape((-1, *values.shape[2:])) for name, values in fitted.samples_by_chain.items()}

    def predict(
        self,
        data: Any,
        *,
        rng_key: Array,
        samples: Samples | None = None,
        num_samples: int | None = 1_000,
        posterior_data: Any | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        return_sites: tuple[str, ...] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Generate predictions using explicit or automatically obtained draws."""
        fitted = self._require_fit()

        # An override applies only to this prediction call.
        kwargs = {
            **fitted.model_kwargs,
            **dict(model_kwargs or {}),
        }

        if samples is None:
            if isinstance(fitted, SviFit):
                posterior_key, rng_key = random.split(rng_key)
                samples = self.sample_posterior(
                    rng_key=posterior_key,
                    num_samples=num_samples,
                    data=posterior_data,
                )
            else:
                samples = self.get_samples()

        predictive = Predictive(
            self.model,
            posterior_samples=samples,
            # Include learned model parameters as well as latent draws
            params=fitted.params if isinstance(fitted, SviFit) else None,
            return_sites=return_sites,
        )
        return predictive(rng_key, data=data, **kwargs)

    def save(self, path: str = "M") -> None:
        save_to = OUTPUT_DIR / f"{path}/{self.name}/model.pkl"
        payload = SavePayload(
            samples=self.samples,
            diagnostics=self.diagnostics,
        )
        with Path(save_to).open("wb") as f:
            pickle.dump(payload.model_dump(), f)
        logger.info(f"Saved model to {save_to}")

    @classmethod
    def load(cls, path: str = "M") -> Self:
        load_from = OUTPUT_DIR / f"{path}/{cls.name}/model.pkl"
        with Path(load_from).open("rb") as f:
            model = pickle.load(f)
        payload = SavePayload.model_validate(model)
        logger.info(f"Loaded model from {load_from}")
        return cls(samples=payload.samples, diagnostics=payload.diagnostics)

    def _require_fit(self) -> SviFit | McmcFit:
        if self.fit_result is None:
            raise RuntimeError("Fit the model before requesting posterior output.")
        return self.fit_result

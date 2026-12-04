"""Base class for numpyro models."""

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import jax.numpy as jnp
import numpy as np
import optax
from cyclopts import Parameter
from jax import Array, device_get, random
from numpyro.infer import ELBO, MCMC, NUTS, SVI, Predictive, Trace_ELBO, initialization
from numpyro.infer.autoguide import AutoGuide, AutoNormal
from pydantic import BaseModel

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


@dataclass
class PosteriorArtifact:
    model_name: str
    samples: dict[str, Array]

    # Constructor settings needed to reconstruct the model instance.
    model_config: dict[str, Any] = field(default_factory=dict)

    # Fixed arguments supplied to the probabilistic model.
    model_kwargs: dict[str, Any] = field(default_factory=dict)

    # Only learned param sites used by the model—not guide-only parameters.
    model_params: dict[str, Array] = field(default_factory=dict)

    inference_method: Inference | None = None

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        arrays: dict[str, np.ndarray] = {}
        array_keys: dict[str, dict[str, str]] = {}

        # Keep site names in JSON and use generated archive keys.
        # This handles arbitrary site names without filename collisions.
        for group, values in (
            ("samples", self.samples),
            ("model_params", self.model_params),
        ):
            array_keys[group] = {}

            for index, (site, value) in enumerate(values.items()):
                key = f"{group}_{index}"
                array = np.asarray(device_get(value))

                if array.dtype.hasobject:
                    raise TypeError(f"{group}[{site!r}] cannot be an object array.")

                arrays[key] = array
                array_keys[group][site] = key

        metadata = {
            "model_name": self.model_name,
            "model_config": self.model_config,
            "model_kwargs": self.model_kwargs,
            "inference_method": self.inference_method,
            "array_keys": array_keys,
        }

        # Configuration must contain JSON-compatible values.
        metadata_json = json.dumps(
            metadata,
            indent=2,
            allow_nan=False,
        )

        np.savez_compressed(directory / "posterior.npz", **arrays)
        (directory / "metadata.json").write_text(
            metadata_json,
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> Self:
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))

        with np.load(directory / "posterior.npz", allow_pickle=False) as archive:

            def read_group(group: str) -> dict[str, Array]:
                return {site: jnp.asarray(archive[key]) for site, key in metadata["array_keys"][group].items()}

            samples = read_group("samples")
            model_params = read_group("model_params")

        return cls(
            model_name=metadata["model_name"],
            samples=samples,
            model_config=metadata["model_config"],
            model_kwargs=metadata["model_kwargs"],
            model_params=model_params,
            inference_method=metadata["inference_method"],
        )


class NumpyroModel(ABC):
    """Base class for numpyro probabilistic models."""

    name: ClassVar[str]

    def __init__(
        self,
    ) -> None:
        self.fit_result: McmcFit | SviFit | None = None
        self.posterior: PosteriorArtifact | None = None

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
        samples = {name: values.reshape((-1, *values.shape[2:])) for name, values in mcmc_fit.samples_by_chain.items()}
        posterior = self._make_posterior(
            samples=samples,
            model_params={},
            model_kwargs=kwargs,
            inference_method="mcmc",
        )

        # Replace existing fitted state only after the run succeeds
        self.fit_result = mcmc_fit
        self.posterior = posterior

        return mcmc_fit

    def fit_svi(
        self,
        data: Any,
        *,
        rng_key: Array,
        num_steps: int = 25_000,
        num_samples: int = 2_000,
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
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")

        kwargs = dict(model_kwargs or {})
        guide = self.make_guide() if guide_factory is None else guide_factory(self.model)
        optimizer = self.make_optimizer(num_steps=num_steps) if optimizer is None else optimizer
        loss = self.make_loss() if loss is None else loss

        # Optimization and posterior sampling use independent keys.
        optimization_key, posterior_key = random.split(rng_key)

        # The engine is local; we keep its fitted output retained below
        engine = SVI(
            model=self.model,
            guide=guide,
            optim=optimizer,
            loss=loss,
        )
        result = engine.run(
            optimization_key,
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

        # Sample directly from the local fitted guide. Calling the instance's
        # sample_posterior() here would depend on self.fit_result being updated.
        samples = guide.sample_posterior(
            posterior_key,
            result.params,
            data,
            sample_shape=(num_samples,),
            **kwargs,
        )

        posterior = self._make_posterior(
            samples=samples,
            # Keeping all fitted params is a safe generic starting point.
            # A model-specific export can later omit guide-only parameters.
            model_params=dict(result.params),
            model_kwargs=kwargs,
            inference_method="svi",
        )

        # Replace both only after optimization and sampling succeed.
        self.fit_result = svi_fit
        self.posterior = posterior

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
        model_kwargs: Mapping[str, Any] | None = None,
        return_sites: tuple[str, ...] | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        """Generate predictions using explicit or automatically obtained draws."""
        posterior = self.posterior
        if posterior is None:
            raise RuntimeError("Fit or load the model before predicting.")

        # An override applies only to this prediction call.
        kwargs = {
            **posterior.model_kwargs,
            **dict(model_kwargs or {}),
        }

        predictive = Predictive(
            self.model,
            posterior_samples=posterior.samples if samples is None else samples,
            # Include learned model parameters as well as latent draws
            params=posterior.model_params,
            return_sites=return_sites,
        )
        return predictive(rng_key, data=data, **kwargs)

    def get_config(self) -> dict[str, Any]:
        """Subclasses return JSON-compatible constructor arguments."""
        return {}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Override if reconstruction requires more than constructor kwargs."""
        return cls(**config)

    def save(self, directory: str | Path) -> None:
        if self.posterior is None:
            raise RuntimeError("Prepare posterior draws before saving.")

        self.posterior.save(directory)

    @classmethod
    def load(cls, directory: str | Path) -> Self:
        posterior = PosteriorArtifact.load(directory)

        if posterior.model_name != cls.name:
            raise ValueError(f"Expected model {cls.name!r}; artifact contains {posterior.model_name!r}.")

        model = cls.from_config(posterior.model_config)
        model.posterior = posterior
        return model

    def _require_fit(self) -> SviFit | McmcFit:
        if self.fit_result is None:
            raise RuntimeError("Fit the model before requesting posterior output.")
        return self.fit_result

    def _make_posterior(
        self,
        *,
        samples: Samples,
        model_params: dict[str, Array],
        model_kwargs: dict[str, Any],
        inference_method: Inference,
    ) -> PosteriorArtifact:
        return PosteriorArtifact(
            model_name=self.name,
            model_config=self.get_config(),
            model_kwargs=dict(model_kwargs),
            samples=samples,
            model_params=model_params,
            inference_method=inference_method,
        )

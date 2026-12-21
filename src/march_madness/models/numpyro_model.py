"""NumPyro fitting, posterior prediction, and artifact persistence."""

import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import jax.numpy as jnp
import numpy as np
import optax
from jax import Array, device_get, random
from numpyro.infer import ELBO, MCMC, NUTS, SVI, Predictive, Trace_ELBO, initialization
from numpyro.infer.autoguide import AutoGuide, AutoNormal

type Inference = Literal[
    "mcmc",
    "svi",
]
type ChainMethod = Literal[
    "parallel",
    "sequential",
    "vectorized",
]

type Samples = dict[str, Array]
type ModelCallable = Callable[..., Any]
type GuideFactory = Callable[[ModelCallable], AutoGuide]


@dataclass(frozen=True)
class SviFit:
    """Store a fitted variational approximation.

    Attributes
    ----------
    guide : AutoGuide
        Fitted guide used to generate posterior draws.
    params : dict[str, Any]
        Optimized model and guide parameters.
    losses : Array
        Optimization losses; negative ELBO estimates with the default loss.
    model_kwargs : dict[str, Any]
        Fixed model and guide arguments used during fitting.
    """

    guide: AutoGuide
    params: dict[str, Any]
    losses: Array
    model_kwargs: dict[str, Any]


@dataclass(frozen=True)
class McmcFit:
    """Store chain-aware draws and sampler diagnostics.

    Attributes
    ----------
    samples_by_chain : dict[str, Array]
        Collected values with leading dimensions ``(chain, draw, ...)``.
    extra_fields : dict[str, Array]
        Sampler diagnostics grouped by chain.
    model_kwargs : dict[str, Any]
        Fixed model arguments used during fitting.
    """

    # Arrays have leading dimensions (chain, draw, ...).
    samples_by_chain: Samples
    extra_fields: dict[str, Array]
    model_kwargs: dict[str, Any]


@dataclass
class PosteriorArtifact:
    """Store prediction inputs independently of the inference engine.

    Parameters
    ----------
    model_name : str
        Identifier of the model that produced the artifact.
    samples : dict[str, Array]
        Posterior draws with one leading draw dimension.
    model_config : dict[str, Any], optional
        JSON-compatible constructor settings for model reconstruction.
    model_kwargs : dict[str, Any], optional
        JSON-compatible fixed model arguments used for prediction.
    model_params : dict[str, Array], optional
        Learned parameter values. SVI exports may include guide-only values.
    inference_method : {"mcmc", "svi"} or None, optional
        Method used to obtain the posterior draws.
    """

    model_name: str
    samples: dict[str, Array]
    model_config: dict[str, Any] = field(default_factory=dict)
    model_kwargs: dict[str, Any] = field(default_factory=dict)
    model_params: dict[str, Array] = field(default_factory=dict)
    inference_method: Inference | None = None

    def save(self, directory: str | Path) -> None:
        """Write metadata and compressed arrays to a directory.

        Parameters
        ----------
        directory : str or Path
            Destination for ``metadata.json`` and ``posterior.npz``.
            Missing directories are created; existing artifact files are overwritten.

        Raises
        ------
        TypeError
            If an array has object dtype or configuration is not JSON-compatible.
        ValueError
            If configuration contains nonfinite floating-point values.
        """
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
        """Read a posterior artifact from disk.

        Parameters
        ----------
        directory : str or Path
            Directory containing ``metadata.json`` and ``posterior.npz``.

        Returns
        -------
        Self
            Artifact with arrays restored as JAX arrays.

        Notes
        -----
        Arrays are loaded without pickle. The active JAX precision configuration
        must support the saved dtypes to preserve their precision.
        """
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
    """Fit NumPyro models and retain a shared prediction artifact.

    Attributes
    ----------
    name : str
        Model identifier defined by each subclass.
    fit_result : SviFit or McmcFit or None
        Latest training output; absent after prediction-only loading.
    posterior : PosteriorArtifact or None
        Prediction-ready draws and configuration created by fitting or loading.

    Notes
    -----
    Subclasses implement ``model`` and may override inference factories.
    Fitting prepares posterior draws; prediction and saving reuse those draws.
    """

    name: ClassVar[str]

    def __init__(
        self,
    ) -> None:
        self.fit_result: McmcFit | SviFit | None = None
        self.posterior: PosteriorArtifact | None = None

    @abstractmethod
    def model(self, data: Any, **kwargs) -> None:
        """Define latent variables, observations, and deterministic outputs.

        Parameters
        ----------
        data : Any
            Prepared model inputs. Leave outcomes unobserved when generating
            new outcomes during prediction.
        **kwargs : Any
            Additional model-specific arguments.

        Notes
        -----
        Subclasses define sites using NumPyro primitives; no return is required.
        """
        ...

    def make_guide(self) -> AutoGuide:
        """Create the default mean-field normal autoguide.

        Returns
        -------
        AutoGuide
            Fresh guide bound to this model and its initialization strategy.
        """
        return AutoNormal(
            self.model,
            init_loc_fn=self.make_init_strategy(),
        )

    def make_optimizer(self, *, num_steps: int) -> optax.GradientTransformation:
        """Create Adam with a linear one-cycle learning-rate schedule.

        Parameters
        ----------
        num_steps : int
            Number of optimization steps used to configure the schedule.

        Returns
        -------
        optax.GradientTransformation
            Optimizer with a peak learning rate of 0.05.
        """
        # schedule = optax.linear_onecycle_schedule(
        #     peak_value=0.05,
        #     transition_steps=num_steps,
        # )
        peak_learning_rate = 0.01
        warmup_fraction = 0.05
        final_learning_rate_fraction = 0.01
        warmup_steps = max(1, round(num_steps * warmup_fraction))
        schedule = optax.warmup_cosine_decay_schedule(
            init_value=peak_learning_rate / 10.0,
            peak_value=peak_learning_rate,
            warmup_steps=warmup_steps,
            decay_steps=num_steps,
            end_value=peak_learning_rate * final_learning_rate_fraction,
        )
        return optax.adam(schedule)

    def make_loss(self) -> ELBO:
        """Create the default variational objective.

        Returns
        -------
        ELBO
            Trace-based negative ELBO loss.
        """
        return Trace_ELBO()

    def make_init_strategy(self) -> Callable[..., Any]:
        """Create the default latent-site initialization strategy.

        Returns
        -------
        Callable
            Strategy using the median of 100 prior samples per site.
        """
        return initialization.init_to_median(num_samples=100)

    def make_kernel(self, **kwargs) -> NUTS:
        """Create the default NUTS transition kernel.

        Parameters
        ----------
        **kwargs : Any
            Additional NUTS options, excluding ``init_strategy``, which is
            supplied by ``make_init_strategy``.

        Returns
        -------
        NUTS
            Kernel bound to this model.
        """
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
        num_samples: int = 2_000,
        chain_method: ChainMethod = "sequential",
        progress_bar: bool = True,
        print_summary: bool = True,
        model_kwargs: Mapping[str, Any] | None = None,
        kernel_kwargs: Mapping[str, Any] | None = None,
        extra_fields: tuple[str, ...] = ("diverging"),
    ) -> McmcFit:
        """Run MCMC and prepare posterior draws for prediction.

        Parameters
        ----------
        data : Any
            Prepared training inputs.
        rng_key : Array
            JAX random key for the inference run.
        num_warmup : int, default 1000
            Positive number of adaptation steps per chain.
        num_chains : int, default 4
            Number of chains.
        num_samples : int, default 2000
            Posterior draws collected per chain.
        chain_method : {"parallel", "sequential", "vectorized"}, default "sequential"
            Chain execution strategy.
        progress_bar : bool, default True
            Whether to display sampling progress.
        print_summary : bool, default True
            Whether to print the sampler summary after fitting.
        model_kwargs : Mapping[str, Any] or None, optional
            Fixed model arguments, retained for prediction and serialization.
        kernel_kwargs : Mapping[str, Any] or None, optional
            Options forwarded to ``make_kernel``.
        extra_fields : tuple[str, ...], default ("diverging",)
            Sampler state fields to collect alongside posterior draws.

        Returns
        -------
        McmcFit
            Chain-aware draws, sampler diagnostics, and model arguments.

        Raises
        ------
        ValueError
            If warmup steps, samples, or chains are not positive.

        Notes
        -----
        Replaces fitted state after the run and artifact construction succeed.
        Prediction draws combine the chain and draw axes.
        """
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
    ) -> SviFit:
        """Optimize a variational guide and prepare posterior draws.

        Parameters
        ----------
        data : Any
            Prepared training inputs, also supplied to posterior sampling.
        rng_key : Array
            JAX random key split between optimization and posterior sampling.
        num_steps : int, default 25000
            Number of optimization steps.
        num_samples : int, default 2000
            Posterior draws to retain for prediction and saving.
        guide_factory : GuideFactory or None, optional
            Factory accepting the model callable. Defaults to ``make_guide``.
        optimizer : optax.GradientTransformation or None, optional
            Configured optimizer. Defaults to ``make_optimizer``.
        loss : ELBO or None, optional
            Variational objective. Defaults to ``make_loss``.
        progress_bar : bool, default True
            Whether to display optimization progress.
        model_kwargs : Mapping[str, Any] or None, optional
            Fixed model and guide arguments, retained for prediction and saving.

        Returns
        -------
        SviFit
            Fitted guide, optimized parameters, losses, and model arguments.

        Raises
        ------
        ValueError
            If optimization steps or posterior samples are not positive.

        Notes
        -----
        Replaces fitted state only after optimization, posterior sampling,
        and artifact construction succeed.
        """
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
        num_samples: int = 2_000,
        data: Any,
    ) -> Samples:
        """Generate additional SVI draws without changing stored draws.

        Parameters
        ----------
        rng_key : Array
            JAX random key for posterior sampling.
        num_samples : int, default 2000
            Number of posterior draws to generate.
        data : Any
            Fitting context required by the guide.

        Returns
        -------
        dict[str, Array]
            Posterior draws with one leading draw dimension.

        Raises
        ------
        RuntimeError
            If no live fit result exists, including after loading.
        TypeError
            If the live fit result is not an SVI fit.
        ValueError
            If the number of samples is not positive.
        """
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
        """Retrieve collected MCMC draws without sampling again.

        Parameters
        ----------
        group_by_chain : bool, default True
            Preserve leading ``(chain, draw)`` dimensions. If False, combine
            them into one draw dimension.

        Returns
        -------
        dict[str, Array]
            Collected values with the requested leading dimensions.

        Raises
        ------
        RuntimeError
            If no live fit result exists, including after loading.
        TypeError
            If the live fit result is not an MCMC fit.

        Notes
        -----
        Use ``posterior.samples`` to access prediction draws after either
        fitting method or loading.
        """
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
    ) -> dict[str, Any]:
        """Generate predictions conditional on prepared posterior draws.

        Parameters
        ----------
        data : Any
            Prepared prediction inputs supplied to the model.
        rng_key : Array
            JAX random key controlling predictive randomness.
        samples : Samples or None, optional
            Replacement posterior draws with one leading draw dimension.
            Defaults to the stored draws without modifying them.
        model_kwargs : Mapping[str, Any] or None, optional
            Overrides for stored model arguments, applied to this call only.
        return_sites : tuple[str, ...] or None, optional
            Site names to return. None uses NumPyro's default selection.

        Returns
        -------
        dict[str, Any]
            Predictive values keyed by site name, with a leading draw dimension.

        Raises
        ------
        RuntimeError
            If no posterior artifact exists.

        Notes
        -----
        Requires fitting or loading even when replacement samples are supplied.
        Does not generate guide draws or modify the stored posterior.
        """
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
        """Return constructor settings needed to reconstruct this model.

        Returns
        -------
        dict[str, Any]
            JSON-compatible settings; empty by default.

        Notes
        -----
        Subclasses with constructor arguments should override this method.
        """
        return {}

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Reconstruct a model without fitted state.

        Parameters
        ----------
        config : dict[str, Any]
            Constructor arguments returned by ``get_config``.

        Returns
        -------
        Self
            Model constructed from the supplied settings.

        Notes
        -----
        Override when reconstruction requires more than constructor keywords.
        """
        return cls(**config)

    def save(self, directory: str | Path) -> None:
        """Save the prepared posterior without serializing training state.

        Parameters
        ----------
        directory : str or Path
            Destination for metadata and arrays. Existing artifact files are
            overwritten; missing directories are created.

        Raises
        ------
        RuntimeError
            If the model has not been fitted or loaded.
        TypeError
            If artifact arrays or configuration cannot be serialized.
        ValueError
            If configuration contains nonfinite floating-point values.
        """
        if self.posterior is None:
            raise RuntimeError("Fit or load the model before saving.")

        self.posterior.save(directory)

    @classmethod
    def load(cls, directory: str | Path) -> Self:
        """Restore a prediction-ready model from a posterior artifact.

        Parameters
        ----------
        directory : str or Path
            Directory containing artifact metadata and compressed arrays.

        Returns
        -------
        Self
            Model with ``posterior`` populated and no live fit result.

        Raises
        ------
        ValueError
            If the artifact's model name differs from this class's name.

        Notes
        -----
        Does not restore the fitted guide, losses, or sampler diagnostics.
        """
        posterior = PosteriorArtifact.load(directory)

        if posterior.model_name != cls.name:
            raise ValueError(f"Expected model {cls.name!r}; artifact contains {posterior.model_name!r}.")

        model = cls.from_config(posterior.model_config)
        model.posterior = posterior
        return model

    def _require_fit(self) -> SviFit | McmcFit:
        if self.fit_result is None:
            raise RuntimeError(
                "This operation requires a live fit result. Call fit_svi() or fit_mcmc(); "
                "loaded models expose saved draws through posterior.samples."
            )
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

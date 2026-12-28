"""Explain benchmark configuration options using their registered schemas."""

from __future__ import annotations

import click

from guidellm.utils.click_pydantic import RegistryConfigOption

from .run import run

__all__ = ["explain"]


@click.command("explain")
@click.argument("option")
@click.argument("kind", required=False)
def explain(option: str, kind: str | None) -> None:
    """Explain a run OPTION and optionally a registered KIND.

    :param option: Run option name, for example ``profile``
    :param kind: Optional registered kind, for example ``concurrent``
    """
    lookup = (
        option
        if option.startswith("-") and not option.startswith("--")
        else f"--{option.removeprefix('--').replace('_', '-')}"
    )
    param = next(
        (
            param
            for param in run.params
            if isinstance(param, click.Option) and lookup in param.opts
        ),
        None,
    )
    if param is None:
        raise click.UsageError(f"Unknown run option: {option}")

    name = next(opt for opt in param.opts if opt.startswith("--")).removeprefix("--")
    click.echo(f"--{name}: {param.help or 'No description available.'}")
    if not isinstance(param, RegistryConfigOption) or param.registry_type is None:
        if kind is not None:
            raise click.UsageError(f"--{name} does not support registered kinds")
        return

    registry = param.registry_type
    names = registry.registered_names()
    if kind is None:
        click.echo(f"Available kinds: {', '.join(names)}")
        return

    model = registry.get_registered_object(kind) if kind in names else None
    if model is None:
        raise click.UsageError(
            f"Unknown {name} kind: {kind}. Choose from: {', '.join(names)}"
        )

    click.echo(f"\n{name} kind: {kind}")
    if model.__doc__:
        click.echo(model.__doc__.strip())
    for field_name, field in model.model_fields.items():
        if field_name == registry.schema_discriminator:
            continue
        required = "required" if field.is_required() else "optional"
        description = field.description or "No description available."
        click.echo(f"  {field_name} ({required}): {description}")

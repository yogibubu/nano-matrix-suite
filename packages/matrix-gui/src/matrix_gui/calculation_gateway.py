"""Single authorization gateway from Keymaker to scientific owner actions."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from matrix_core import (
    CALCULATION_AUTHORIZATION_BUNDLE_ENV,
    CalculationLaunchAuthorization,
    CalculationLaunchPlan,
    CalculationResources,
    build_calculation_launch_plan,
    load_calculation_protocol_atlas,
    require_calculation_launch_authorization,
    sha256_file,
    write_calculation_authorization_bundle,
)


@dataclass(frozen=True)
class PreparedGatewayCalculation:
    """Owner-built action bound to one protocol and exact launch plan."""

    protocol_id: str
    protocol_atlas_sha256: str
    action: Any
    launch_plan: CalculationLaunchPlan


@dataclass(frozen=True)
class PreparedGatewayCommand:
    """One protocol-bound command awaiting exact user authorization."""

    protocol_id: str
    protocol_atlas_sha256: str
    launch_plan: CalculationLaunchPlan


@dataclass(frozen=True)
class AuthorizedGatewayEnvironment:
    """Opaque proof that one exact gateway plan was user-authorized."""

    protocol_id: str
    protocol_atlas_sha256: str
    launch_plan: CalculationLaunchPlan
    variables: tuple[tuple[str, str], ...]

    def as_environment(self) -> dict[str, str]:
        return dict(self.variables)

    def validate_launch(
        self,
        *,
        protocol_id: str,
        command: tuple[str, ...],
        input_path: Path,
        workdir: Path,
    ) -> None:
        """Reject reuse for a different protocol, command, input or directory."""

        plan = self.launch_plan
        if str(protocol_id).strip() != self.protocol_id:
            raise ValueError("authorized gateway protocol does not match the request")
        if tuple(command) != tuple(plan.command):
            raise ValueError("authorized gateway command does not match the launch")
        if input_path.resolve() != Path(plan.input_path).resolve():
            raise ValueError("authorized gateway input does not match the launch")
        if workdir.resolve() != Path(plan.workdir).resolve():
            raise ValueError("authorized gateway workdir does not match the launch")
        if sha256_file(input_path) != plan.input_sha256:
            raise ValueError("authorized gateway input content changed after authorization")


def prepare_gateway_command(
    *,
    protocol: str,
    command: tuple[str, ...],
    backend: str,
    input_path: Path | str,
    resources: CalculationResources,
    host: str,
    workdir: Path | str,
) -> PreparedGatewayCommand:
    """Bind an owner command to a versioned protocol and immutable plan."""

    atlas = load_calculation_protocol_atlas()
    contract = atlas.resolve(protocol)
    normalized_command = tuple(str(item) for item in command)
    if not normalized_command:
        raise ValueError("scientific owner produced an empty calculation command")
    plan = build_calculation_launch_plan(
        backend=f"KEYMAKER/{contract.protocol_id}/{str(backend).strip()}",
        host=host,
        workdir=workdir,
        input_path=input_path,
        command=normalized_command,
        resources=resources,
    )
    return PreparedGatewayCommand(
        protocol_id=contract.protocol_id,
        protocol_atlas_sha256=atlas.sha256,
        launch_plan=plan,
    )


def prepare_gateway_calculation(
    *,
    protocol: str,
    action: Any,
    backend: str,
    input_path: Path | str,
    resources: CalculationResources,
    host: str,
    workdir: Path | str,
) -> PreparedGatewayCalculation:
    """Bind an already owner-prepared action to the immutable Keymaker plan."""

    request = action.request
    prepared = prepare_gateway_command(
        protocol=protocol,
        command=tuple(str(item) for item in request.command),
        backend=backend,
        input_path=input_path,
        resources=resources,
        host=host,
        workdir=workdir,
    )
    return PreparedGatewayCalculation(
        protocol_id=prepared.protocol_id,
        protocol_atlas_sha256=prepared.protocol_atlas_sha256,
        action=action,
        launch_plan=prepared.launch_plan,
    )


def authorize_gateway_environment(
    prepared: PreparedGatewayCommand,
    authorization: CalculationLaunchAuthorization,
    *,
    bundle_path: Path | str,
) -> AuthorizedGatewayEnvironment:
    """Return the sole environment addition allowed for an authorized workflow."""

    require_calculation_launch_authorization(prepared.launch_plan, authorization)
    bundle = write_calculation_authorization_bundle(
        bundle_path,
        prepared.launch_plan,
        authorization,
    )
    return AuthorizedGatewayEnvironment(
        protocol_id=prepared.protocol_id,
        protocol_atlas_sha256=prepared.protocol_atlas_sha256,
        launch_plan=prepared.launch_plan,
        variables=((CALCULATION_AUTHORIZATION_BUNDLE_ENV, str(bundle)),),
    )


def authorize_gateway_calculation(
    prepared: PreparedGatewayCalculation,
    authorization: CalculationLaunchAuthorization,
    *,
    bundle_path: Path | str,
) -> Any:
    """Validate the exact plan and inject only its descendant authorization."""

    require_calculation_launch_authorization(prepared.launch_plan, authorization)
    bundle = write_calculation_authorization_bundle(
        bundle_path,
        prepared.launch_plan,
        authorization,
    )
    request = prepared.action.request
    return replace(
        prepared.action,
        request=replace(
            request,
            environment={
                **dict(request.environment),
                CALCULATION_AUTHORIZATION_BUNDLE_ENV: str(bundle),
            },
            parameters={
                **dict(request.parameters),
                "calculation_protocol": prepared.protocol_id,
                "calculation_protocol_atlas_sha256": prepared.protocol_atlas_sha256,
            },
        ),
    )


__all__ = [
    "AuthorizedGatewayEnvironment",
    "PreparedGatewayCalculation",
    "PreparedGatewayCommand",
    "authorize_gateway_calculation",
    "authorize_gateway_environment",
    "prepare_gateway_calculation",
    "prepare_gateway_command",
]

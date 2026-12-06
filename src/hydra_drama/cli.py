"""Hydra CLI (`hydra`): full-stack AI short-drama compilation, preflight, and execution."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from .comfy.client import ComfyHttpClient
from .comfy.preflight import inspect_comfy_environment
from .compiler.script_llm import compile_script_to_episode_spec
from .config import load_config
from .importers.studio_v1 import import_studio_pack
from .models_catalog import MODEL_CATALOG, render_bootstrap_script
from .pipeline import StopStage, load_or_import_episode_spec, run_episode_pipeline
from .schema.episode import HydraEpisodeSpec

app = typer.Typer(
    name="hydra",
    help="Hydra unified AI short-drama pipeline (Audio-First + Qwen-Edit-2511 + FastH3-OmniRef + NAG)",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Inspect canonical GPU models or generate cloud pod provisioning scripts")
app.add_typer(models_app, name="models")

console = Console()


@models_app.command("list")
def models_list() -> None:
    """List canonical model slots required across any Linux/Windows GPU ComfyUI host."""
    table = Table(title="Hydra Canonical Model Catalog")
    table.add_column("Slot", style="cyan", no_wrap=True)
    table.add_column("Stage", style="magenta")
    table.add_column("Required")
    table.add_column("ComfyUI Subdir")
    table.add_column("Primary HF Source")

    for spec in MODEL_CATALOG:
        table.add_row(
            spec.slot,
            spec.stage,
            "Yes" if spec.required else "Optional/Fallback",
            spec.comfy_subdir,
            f"{spec.hf_repo} :: {spec.hf_filename}",
        )
    console.print(table)


@models_app.command("bootstrap-script")
def models_bootstrap_script(
    comfy_dir: Annotated[
        str, typer.Option("--comfy-dir", help="Target ComfyUI root on GPU host")
    ] = "/workspace/ComfyUI",
) -> None:
    """Emit a portable bash script to download all Hydra weights onto any fresh GPU container."""
    typer.echo(render_bootstrap_script(comfy_dir=comfy_dir), nl=False)


@app.command("preflight")
def preflight_cmd(
    config_path: Annotated[
        Path | None, typer.Option("-c", "--config", help="Optional YAML config override")
    ] = None,
    url: Annotated[
        str | None, typer.Option("--url", help="Override ComfyUI server URL (e.g. https://pod:8188)")
    ] = None,
) -> None:
    """Probe any local or remote ComfyUI server over HTTP and verify nodes, models, and anti-flash settings."""
    cfg = load_config(config_path, comfy_url=url)
    with ComfyHttpClient(cfg.comfy) as client:
        stats = client.get_system_stats()
        obj_info = client.get_object_info()

    report = inspect_comfy_environment(
        comfy_url=cfg.comfy.url,
        system_stats=stats,
        object_info=obj_info,
        h3_cfg=cfg.h3,
        keyframe_cfg=cfg.keyframe,
    )

    console.print(f"[bold]ComfyUI Host:[/bold] {report.comfy_url}")
    console.print(f"[bold]GPUs:[/bold] {', '.join(report.gpu_devices) or 'Unknown'}")
    console.print(f"[bold]TTS Backend:[/bold] {report.tts_backend}")

    if report.h3_plan:
        p = report.h3_plan
        console.print(
            f"[bold green]H3 Sampling Plan:[/bold green] {p.mode} | UNet={p.unet_name} | "
            f"LoRA={p.turbo_lora_name or 'None'} | steps={p.steps} | "
            f"shift=({p.shift_video}, {p.shift_audio}) | NAG={p.nag_backend}"
        )

    for warn in report.warnings:
        console.print(f"[yellow]Warning:[/yellow] {warn}")

    if report.missing_nodes:
        console.print(f"[red]Missing Nodes:[/red] {report.missing_nodes}")
    if report.missing_models:
        console.print(f"[red]Missing Models:[/red] {', '.join(report.missing_models)}")

    if not report.is_ready_for_full_run:
        raise typer.Exit(code=2)
    console.print("[bold green]Preflight PASSED — GPU environment ready for Hydra.[/bold green]")


@app.command("compile")
def compile_cmd(
    script_path: Annotated[
        Path, typer.Argument(exists=True, help="Markdown/text script or story synopsis")
    ],
    output_path: Annotated[
        Path, typer.Option("-o", "--output", help="Destination HydraEpisodeSpec v1 JSON")
    ],
    episode: Annotated[int, typer.Option("--episode", "-e", help="Episode number")] = 1,
    config_path: Annotated[
        Path | None, typer.Option("-c", "--config", help="Optional YAML config")
    ] = None,
) -> None:
    """Compile a raw script/synopsis via LLM directly into a validated `HydraEpisodeSpec v1`."""
    cfg = load_config(config_path)
    text = script_path.read_text(encoding="utf-8")
    spec = compile_script_to_episode_spec(text, cfg, episode=episode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    console.print(
        f"[green]Compiled[/green] [bold]{spec.title}[/bold] (ep{spec.episode}: {len(spec.shots)} shots, "
        f"{len(spec.scenes)} scenes) -> {output_path}"
    )


@app.command("import-studio")
def import_studio_cmd(
    pack_path: Annotated[
        Path, typer.Argument(exists=True, help="Legacy short-drama-studio JSON pack")
    ],
    output_path: Annotated[
        Path, typer.Option("-o", "--output", help="Destination HydraEpisodeSpec JSON")
    ],
    episode: Annotated[int, typer.Option("--episode", "-e", help="Episode number to import")] = 1,
    config_path: Annotated[
        Path | None, typer.Option("-c", "--config", help="Optional YAML config")
    ] = None,
) -> None:
    """Sanitize and upgrade a legacy `video-pipeline@1` export into `HydraEpisodeSpec v1`."""
    cfg = load_config(config_path)
    spec = import_studio_pack(pack_path, cfg, episode=episode)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    console.print(
        f"[green]Imported[/green] [bold]{spec.title}[/bold] (ep{spec.episode}: {len(spec.shots)} shots, "
        f"{len(spec.characters)} entities, {len(spec.scenes)} scenes) -> {output_path}"
    )
    for w in spec.import_warnings:
        console.print(f"  [yellow]• {w}[/yellow]")


@app.command("inspect")
def inspect_cmd(
    spec_path: Annotated[
        Path, typer.Argument(exists=True, help="Path to HydraEpisodeSpec v1 JSON")
    ],
) -> None:
    """Display resolved Audio-First `17k+5` frame timelines, continuity anchors, and modality routing."""
    spec = HydraEpisodeSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    console.print(
        f"[bold]{spec.title}[/bold] ({spec.project_id}) · Episode {spec.episode} · "
        f"{len(spec.shots)} shots · {len(spec.scenes)} scenes"
    )

    table = Table(show_lines=False)
    table.add_column("Shot", style="cyan", no_wrap=True)
    table.add_column("Scene")
    table.add_column("Framing")
    table.add_column("Cast")
    table.add_column("Continuity")
    table.add_column("Audio Mode", style="magenta")
    table.add_column("Frames (17k+5)", justify="right")
    table.add_column("Grid Sec", justify="right")
    table.add_column("Dialogue Window")

    for s in spec.shots:
        tl = s.timeline
        frames_str = str(tl.target_frames) if tl else "-"
        sec_str = f"{tl.grid_duration_sec:.2f}s" if tl else "-"
        if s.dialogue_turns:
            spans = [
                f"{t.speaker_id}[{t.resolved_start_sec or 0:.2f}..{t.resolved_end_sec or 0:.2f}s]"
                for t in s.dialogue_turns
            ]
            dlg_str = ", ".join(spans)
        else:
            dlg_str = "-"
        table.add_row(
            s.id,
            s.scene_id,
            s.framing,
            ",".join(s.character_ids) or "(none)",
            f"carry<-{s.carry_from_shot_id}" if s.continuity_mode == "bounded_carry" else "fresh_anchor",
            s.audio_mode,
            frames_str,
            sec_str,
            dlg_str,
        )
    console.print(table)


@app.command("run")
def run_cmd(
    input_path: Annotated[
        Path, typer.Argument(exists=True, help="HydraEpisodeSpec v1 JSON or legacy Studio pack")
    ],
    run_dir: Annotated[
        Path, typer.Option("--run-dir", "-d", help="Directory for stage artifacts & resumable manifest")
    ],
    config_path: Annotated[
        Path | None, typer.Option("-c", "--config", help="Optional YAML config override")
    ] = None,
    url: Annotated[
        str | None, typer.Option("--url", help="Override ComfyUI server URL (e.g. https://pod:8188)")
    ] = None,
    episode: Annotated[int, typer.Option("--episode", "-e", help="Episode number (for legacy pack)")] = 1,
    until_stage: Annotated[
        StopStage,
        typer.Option(
            "--until-stage",
            help="Stop after a specific stage (e.g. `s3_keyframe` to review Storyboard Contact Sheet)",
        ),
    ] = "s6_master",
    shots: Annotated[
        list[str] | None, typer.Option("--shot", help="Render only specific shot IDs (repeatable)")
    ] = None,
    bgm: Annotated[
        Path | None, typer.Option("--bgm", exists=True, help="Optional BGM WAV for sidechain ducking")
    ] = None,
) -> None:
    """Execute the end-to-end Hydra DAG (Stage 0 -> Stage 2 -> Stage 3 -> Stage 4/5 -> Stage 6)."""
    cfg = load_config(config_path, comfy_url=url)
    spec = load_or_import_episode_spec(input_path, cfg, episode=episode)
    res = run_episode_pipeline(
        spec,
        cfg,
        run_dir,
        until_stage=until_stage,
        only_shots=set(shots) if shots else None,
        bgm_wav_path=bgm,
    )
    console.print(f"[bold green]Hydra run completed up to `{until_stage}`[/bold green]")
    console.print(f"  • Manifest: {res.manifest_path}")
    console.print(f"  • Audit Report: {res.audit_report_path}")
    if res.storyboard_sheet_path:
        console.print(f"  • Storyboard Contact Sheet: {res.storyboard_sheet_path}")
    if res.master_result:
        console.print(f"  • Master Audio WAV: {res.master_result.master_wav_path}")
        if res.master_result.srt_path:
            console.print(f"  • Subtitle SRT: {res.master_result.srt_path}")
        if res.master_result.master_mp4_path:
            console.print(f"  • Final Voiced MP4: {res.master_result.master_mp4_path}")


if __name__ == "__main__":
    app()

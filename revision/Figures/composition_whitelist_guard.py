from pathlib import Path
from prepare_figure_inputs import ensure_prepared, AUDIT_NAME


def require_current_panels(panel_paths):
    prepared = ensure_prepared()
    audit = prepared / AUDIT_NAME
    if not audit.is_file():
        raise RuntimeError('No verified corpus-filtered input audit exists')
    for panel in panel_paths:
        panel = Path(panel)
        if not panel.is_file():
            raise FileNotFoundError(f'Cannot compose missing figure panel: {panel}')
        if panel.stat().st_mtime_ns < audit.stat().st_mtime_ns:
            raise RuntimeError(
                f'Figure panel {panel} predates current whitelist filtering. '
                'Regenerate its plot from the updated filtered JSONLs before composing.'
            )

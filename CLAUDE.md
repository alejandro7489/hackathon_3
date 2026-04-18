# Contexto para Claude Code (Jebi Hackathon 2026 - Grupo 03)

## Proyecto

- Pipeline Python: IMU + video (YOLOv8 + tracking), salidas en `outputs/`.
- Entrypoint de evaluación: `bash run.sh` (lee `inputs/`, escribe `outputs/`).
- Código principal: `solution/main.py` (argumentos: `python -m solution.main --help`).

## Comandos útiles

```bash
# Pipeline (Windows: misma línea sin bash)
python -m solution.main --inputs inputs --outputs outputs

# Ajustes recomendados si la alineación IMU-video es débil
python -m solution.main --inputs inputs --outputs outputs --video-offset-s 2.63 --min-segment-s 5 --max-segment-s 60
```

## Reglas

- No commitear API keys; `.env` y claves en `.gitignore`.
- No commitear videos pesados en `inputs/` (gitignore).

## Documentación Anthropic

- Claude Code: https://docs.anthropic.com/en/docs/claude-code

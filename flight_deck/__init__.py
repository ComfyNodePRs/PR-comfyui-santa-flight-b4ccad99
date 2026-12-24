"""Internal package for Santa Flight 4.0.

Planned layout (filled in sprint by sprint):
  flight_deck/_shared/   modules copied from ComfyUI-OldTimeRadio (env, ffmpeg, proc,
                 gpu_residency, pathbudget, host_caps, node_progress), each
                 with a header naming the OTR commit it came from
  flight_deck/_video/    LTX-2.5 silent lane, recipe, wrapper bridge, frame contract
  flight_deck/providers/ data and camera adapters behind one registry
  flight_deck/nodes/     the ComfyUI node classes
"""

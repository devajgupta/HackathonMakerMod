"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  ChevronDown,
  ChevronRight,
  Loader2,
  Play,
  Plus,
  Square,
  Trash2,
  XCircle,
} from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { LogViewer } from "@/components/common/log-viewer";
import {
  useMotorState,
  MotorPanel,
  CameraFeedPanel,
} from "@/components/common/robot-display";
import { useWebSocket } from "@/hooks/use-websocket";
import { services } from "@/lib/services";
import { INFERENCE_MODELS } from "@/lib/wizard-types";
import { useWizard } from "../wizard-provider";
import { StepCard } from "../step-card";

// ---------------------------------------------------------------------------
// Persistent policy path storage (localStorage)
// ---------------------------------------------------------------------------

const POLICY_PATHS_KEY = "lerobot_trained_policy_paths";
const LAST_INFERENCE_REPO_KEY = "lerobot_last_inference_repo_id";

function getLastInferenceRepoId(): string | null {
  try {
    return localStorage.getItem(LAST_INFERENCE_REPO_KEY);
  } catch {
    return null;
  }
}

function saveLastInferenceRepoId(repoId: string) {
  try {
    localStorage.setItem(LAST_INFERENCE_REPO_KEY, repoId.trim());
  } catch {}
}

function withEvalPrefix(repoId: string): string {
  const trimmed = repoId.trim();
  if (!trimmed) return trimmed;
  const slashIdx = trimmed.lastIndexOf("/");
  if (slashIdx === -1) {
    return trimmed.startsWith("eval_") ? trimmed : `eval_${trimmed}`;
  }
  const owner = trimmed.slice(0, slashIdx);
  const name = trimmed.slice(slashIdx + 1);
  if (!name) return trimmed;
  return name.startsWith("eval_") ? trimmed : `${owner}/eval_${name}`;
}

interface SavedPolicy {
  path: string;
  savedAt: string;
}

function getSavedPolicies(): SavedPolicy[] {
  try {
    const raw = localStorage.getItem(POLICY_PATHS_KEY);
    return raw ? (JSON.parse(raw) as SavedPolicy[]) : [];
  } catch {
    return [];
  }
}

function savePolicyPath(path: string) {
  const trimmed = path.trim();
  if (!trimmed) return;
  const existing = getSavedPolicies();
  if (existing.some((p) => p.path === trimmed)) return;
  const updated = [{ path: trimmed, savedAt: new Date().toISOString() }, ...existing];
  localStorage.setItem(POLICY_PATHS_KEY, JSON.stringify(updated));
}

function removePolicyPath(path: string) {
  const existing = getSavedPolicies();
  localStorage.setItem(
    POLICY_PATHS_KEY,
    JSON.stringify(existing.filter((p) => p.path !== path))
  );
}

// ---------------------------------------------------------------------------
// Slot types and helpers
// ---------------------------------------------------------------------------

interface InferenceSlot {
  id: string;
  policyPath: string;
  repoId: string;
}

let _slotCounter = 0;
function makeSlot(policyPath = "", repoId = ""): InferenceSlot {
  return { id: `slot-${++_slotCounter}`, policyPath, repoId };
}

// Derive final HF repo ID for a slot: explicit repoId wins; otherwise infer
// from the policy path so the owner prefix is preserved.
function slotFinalRepoId(slot: InferenceSlot): string {
  if (slot.repoId.trim()) return withEvalPrefix(slot.repoId.trim());
  const policy = slot.policyPath.trim();
  const slashIdx = policy.lastIndexOf("/");
  if (slashIdx > 0) {
    const owner = policy.slice(0, slashIdx);
    const name = policy.slice(slashIdx + 1);
    return `${owner}/eval_${name}`;
  }
  const name = policy.split("/").pop() || "policy";
  return `eval_${name}`;
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export function InferenceStep() {
  const { state, dispatch } = useWizard();
  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [showLogs, setShowLogs] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [savedPolicies, setSavedPolicies] = useState<SavedPolicy[]>([]);
  const [openDropdownSlotId, setOpenDropdownSlotId] = useState<string | null>(null);

  // Slot list — default 3, first seeded from wizard state
  const [slots, setSlots] = useState<InferenceSlot[]>(() => [
    makeSlot(state.inferenceConfig.policyPath, state.inferenceConfig.repoId),
    makeSlot(),
    makeSlot(),
  ]);

  // Queue state: which slot (within filledSlots) is currently running
  const [currentSlotIdx, setCurrentSlotIdx] = useState(0);
  const [queueActive, setQueueActive] = useState(false);

  // Refs so the polling closure can always read the latest queue state without
  // capturing stale values via useCallback dependencies.
  const queueRef = useRef<{ slots: InferenceSlot[]; nextIdx: number } | null>(null);
  const startSlotRef = useRef<((slot: InferenceSlot) => Promise<void>) | undefined>(undefined);

  const hardwareReady =
    state.completedSteps[0] &&
    state.completedSteps[1] &&
    state.completedSteps[2] &&
    state.completedSteps[3];
  const isRunning = state.inferenceProcessId !== null;

  const { logs, isConnected, clearLogs } = useWebSocket(state.inferenceProcessId);

  const config = state.inferenceConfig;

  // Load saved policies on mount
  useEffect(() => {
    setSavedPolicies(getSavedPolicies());
  }, []);

  // Close any open dropdown when clicking outside the dropdowns
  useEffect(() => {
    function handleClick() {
      setOpenDropdownSlotId(null);
    }
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  // Pre-fill slot 0 from the training step's output model
  useEffect(() => {
    if (state.trainingOutputModelId) {
      savePolicyPath(state.trainingOutputModelId);
      setSavedPolicies(getSavedPolicies());
      setSlots((prev) => {
        if (prev[0].policyPath) return prev;
        const updated = [...prev];
        updated[0] = { ...updated[0], policyPath: state.trainingOutputModelId! };
        return updated;
      });
    }
  }, [state.trainingOutputModelId]);

  // Motor + camera live feeds (only when displayData is on)
  const { motors, motorOrder, frequency } = useMotorState(
    logs,
    isRunning && config.displayData
  );
  const selectedCameraFeeds = state.cameraSelections
    .filter((c) => c.included && c.name)
    .map((c) => ({ opencvIndex: c.opencvIndex, name: c.name }));

  // ── Polling ────────────────────────────────────────────────────────────────

  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const startPolling = useCallback(
    (processId: string) => {
      stopPolling();
      pollRef.current = setInterval(async () => {
        try {
          const status = await services.getInferenceStatus(processId);

          if (status.state === "error") {
            setErrorMsg(status.error_message || "Process exited with an error");
            setShowLogs(true);
            services.stopInference(processId).catch(() => {});
            dispatch({ type: "SET_INFERENCE_PROCESS_ID", id: null });
            queueRef.current = null;
            setQueueActive(false);
            setCurrentSlotIdx(0);
            stopPolling();
          } else if (status.state === "stopped") {
            services.stopInference(processId).catch(() => {});
            dispatch({ type: "SET_INFERENCE_PROCESS_ID", id: null });
            stopPolling();

            // Advance to next slot if the queue is still active
            const q = queueRef.current;
            if (q && q.nextIdx < q.slots.length) {
              const nextSlot = q.slots[q.nextIdx];
              queueRef.current = { ...q, nextIdx: q.nextIdx + 1 };
              setCurrentSlotIdx(q.nextIdx);
              void startSlotRef.current?.(nextSlot);
            } else {
              queueRef.current = null;
              setQueueActive(false);
              setCurrentSlotIdx(0);
            }
          }
        } catch {
          setErrorMsg("Lost connection to process");
          setShowLogs(true);
          dispatch({ type: "SET_INFERENCE_PROCESS_ID", id: null });
          queueRef.current = null;
          setQueueActive(false);
          stopPolling();
        }
      }, 2000);
    },
    [stopPolling, dispatch]
  );

  // Resume polling if a process was already running when the component mounts
  useEffect(() => {
    if (state.inferenceProcessId) {
      startPolling(state.inferenceProcessId);
    }
    return stopPolling;
  }, [state.inferenceProcessId, startPolling, stopPolling]);

  // ── Start a single slot ────────────────────────────────────────────────────

  const startSlot = useCallback(
    async (slot: InferenceSlot) => {
      setStarting(true);
      setErrorMsg(null);
      setShowLogs(false);
      try {
        await services.saveConfig(state);
        await services.stopCameraStreams().catch(() => {});
        const finalRepoId = slotFinalRepoId(slot);
        const res = await services.startInference({
          ...config,
          policyPath: slot.policyPath,
          repoId: finalRepoId,
        });
        saveLastInferenceRepoId(finalRepoId);
        savePolicyPath(slot.policyPath);
        setSavedPolicies(getSavedPolicies());
        dispatch({ type: "SET_INFERENCE_PROCESS_ID", id: res.process_id });
        startPolling(res.process_id);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to start inference");
        setShowLogs(true);
        queueRef.current = null;
        setQueueActive(false);
        setCurrentSlotIdx(0);
      } finally {
        setStarting(false);
      }
    },
    [config, dispatch, startPolling, state]
  );

  // Keep the ref current so startPolling's closure can call the latest version
  useEffect(() => {
    startSlotRef.current = startSlot;
  }, [startSlot]);

  // ── Derived values ─────────────────────────────────────────────────────────

  const filledSlots = slots.filter((s) => s.policyPath.trim() !== "");

  const canStart =
    hardwareReady &&
    filledSlots.length > 0 &&
    config.task.trim() !== "" &&
    config.numEpisodes > 0 &&
    config.episodeTimeS > 0 &&
    (config.modelType === "act" || config.modelType === "smolvla");

  const canPipeline = canStart && filledSlots.length > 1;

  // ID of the slot card that is currently executing (for highlighting)
  const runningSlotId = isRunning ? filledSlots[currentSlotIdx]?.id ?? null : null;

  // ── Handlers ───────────────────────────────────────────────────────────────

  async function handleStartPipeline() {
    if (!canPipeline) return;
    setStarting(true);
    setErrorMsg(null);
    setShowLogs(false);
    // Pipeline runs as a single process — no queue needed
    queueRef.current = null;
    setQueueActive(false);
    setCurrentSlotIdx(0);
    try {
      await services.saveConfig(state);
      await services.stopCameraStreams().catch(() => {});
      const res = await services.startPipelineInference({
        stages: filledSlots.map((s) => ({
          policy_path: s.policyPath,
          repo_id: slotFinalRepoId(s),
          num_episodes: config.numEpisodes,
          task: config.task,
          episode_time_s: config.episodeTimeS,
        })),
        display_data: config.displayData,
        fps: 30,
        max_relative_target: config.maxRelativeTarget,
      });
      dispatch({ type: "SET_INFERENCE_PROCESS_ID", id: res.process_id });
      startPolling(res.process_id);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to start pipeline");
      setShowLogs(true);
    } finally {
      setStarting(false);
    }
  }

  async function handleStart() {
    if (!canStart || filledSlots.length === 0) return;
    setCurrentSlotIdx(0);
    if (filledSlots.length > 1) {
      queueRef.current = { slots: filledSlots, nextIdx: 1 };
      setQueueActive(true);
    } else {
      queueRef.current = null;
      setQueueActive(false);
    }
    await startSlot(filledSlots[0]);
  }

  async function handleStop() {
    if (!state.inferenceProcessId) return;
    // Cancel queue before clearing isRunning so polling doesn't chain
    queueRef.current = null;
    setQueueActive(false);
    setCurrentSlotIdx(0);
    setStopping(true);
    stopPolling();
    try {
      await services.stopInference(state.inferenceProcessId);
    } finally {
      dispatch({ type: "SET_INFERENCE_PROCESS_ID", id: null });
      setStopping(false);
    }
  }

  function updateConfig(partial: Partial<typeof config>) {
    dispatch({ type: "SET_INFERENCE_CONFIG", config: partial });
  }

  function updateSlot(id: string, partial: Partial<InferenceSlot>) {
    setSlots((prev) => prev.map((s) => (s.id === id ? { ...s, ...partial } : s)));
  }

  function removeSlot(id: string) {
    setSlots((prev) => (prev.length > 1 ? prev.filter((s) => s.id !== id) : prev));
  }

  const hasLogs = logs.length > 0;

  // ── Render ─────────────────────────────────────────────────────────────────

  return (
    <StepCard
      title="Inference"
      description="Run trained policies to autonomously control the robot."
      showNext={false}
    >
      <div className="space-y-5">
        {!hardwareReady && (
          <Alert>
            <AlertTriangle className="h-4 w-4" />
            <AlertDescription>
              Robot type, ports, cameras, and calibration must be configured
              before running inference.
            </AlertDescription>
          </Alert>
        )}

        {/* ── Policy model type ── */}
        <div className="space-y-1.5">
          <Label htmlFor="model-type">Policy Model</Label>
          <Select
            value={config.modelType}
            onValueChange={(v) => updateConfig({ modelType: v })}
            disabled={isRunning}
          >
            <SelectTrigger id="model-type">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {INFERENCE_MODELS.map((model) => (
                <SelectItem
                  key={model.value}
                  value={model.value}
                  disabled={!model.supported}
                >
                  <span className="flex items-center gap-2">
                    {model.label}
                    {!model.supported && (
                      <Badge variant="secondary" className="text-[10px] px-1.5 py-0">
                        Coming Soon
                      </Badge>
                    )}
                  </span>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>

        <Separator />

        {/* ── Slot list ── */}
        <div className="space-y-3">
          <Label>Models to Run</Label>
          <p className="text-xs text-muted-foreground -mt-1">
            Fill in one or more policy paths. They will run sequentially in order.
          </p>

          {slots.map((slot, idx) => {
            const isActiveSlot = slot.id === runningSlotId;
            const dropdownOpen = openDropdownSlotId === slot.id;
            const derivedRepoId = slot.policyPath.trim() ? slotFinalRepoId(slot) : null;
            const showRepoWarning =
              slot.repoId.trim() === "" &&
              slot.policyPath.trim() !== "" &&
              withEvalPrefix(slotFinalRepoId(slot)) === getLastInferenceRepoId();

            return (
              <div
                key={slot.id}
                className={`rounded-lg border p-3 space-y-2.5 transition-colors ${
                  isActiveSlot
                    ? "border-blue-400 bg-blue-50/40 dark:border-blue-700 dark:bg-blue-950/30"
                    : "bg-muted/20"
                }`}
              >
                {/* Slot header */}
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="flex h-5 w-5 items-center justify-center rounded-full bg-muted text-[10px] font-semibold text-muted-foreground">
                      {idx + 1}
                    </span>
                    {isActiveSlot && (
                      <span className="flex items-center gap-1 text-xs text-blue-600 dark:text-blue-400 font-medium">
                        <Loader2 className="h-3 w-3 animate-spin" />
                        Running
                      </span>
                    )}
                  </div>
                  {slots.length > 1 && (
                    <button
                      type="button"
                      disabled={isRunning}
                      onClick={() => removeSlot(slot.id)}
                      className="text-muted-foreground hover:text-destructive transition-colors disabled:opacity-40"
                      title="Remove this slot"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                {/* Policy path */}
                <div className="space-y-1">
                  <Label className="text-xs text-muted-foreground">Policy Path</Label>
                  <div
                    className="relative"
                    onMouseDown={(e) => e.stopPropagation()}
                  >
                    <div className="flex gap-1.5">
                      <Input
                        placeholder="username/my_policy or /local/path/to/outputs/train"
                        value={slot.policyPath}
                        onChange={(e) =>
                          updateSlot(slot.id, { policyPath: e.target.value })
                        }
                        onFocus={() =>
                          savedPolicies.length > 0 &&
                          setOpenDropdownSlotId(slot.id)
                        }
                        disabled={isRunning}
                        className="flex-1 h-8 text-sm"
                      />
                      {savedPolicies.length > 0 && (
                        <Button
                          type="button"
                          variant="outline"
                          size="icon"
                          className="h-8 w-8 shrink-0"
                          disabled={isRunning}
                          onClick={() =>
                            setOpenDropdownSlotId(dropdownOpen ? null : slot.id)
                          }
                        >
                          <ChevronDown className="h-3.5 w-3.5" />
                        </Button>
                      )}
                    </div>

                    {/* Saved policies dropdown */}
                    {dropdownOpen && savedPolicies.length > 0 && (
                      <div className="absolute z-50 mt-1 w-full rounded-md border bg-popover shadow-lg">
                        <div className="p-1">
                          <p className="px-2 py-1 text-[10px] font-medium text-muted-foreground uppercase tracking-wider">
                            Trained Policies
                          </p>
                          {savedPolicies.map((p) => (
                            <div
                              key={p.path}
                              className="flex items-center gap-1 rounded-sm hover:bg-accent group"
                            >
                              <button
                                type="button"
                                className="flex-1 text-left px-2 py-1.5 text-sm font-mono truncate"
                                onClick={() => {
                                  updateSlot(slot.id, { policyPath: p.path });
                                  setOpenDropdownSlotId(null);
                                }}
                              >
                                {p.path}
                              </button>
                              <button
                                type="button"
                                className="p-1 mr-1 rounded opacity-0 group-hover:opacity-100 hover:bg-destructive/10 text-muted-foreground hover:text-destructive transition-opacity"
                                title="Remove from saved policies"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  removePolicyPath(p.path);
                                  setSavedPolicies(getSavedPolicies());
                                }}
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Eval repo ID */}
                <div className="space-y-1">
                  <Label className="text-xs text-muted-foreground">
                    Eval Repo ID{" "}
                    <span className="font-normal opacity-70">
                      — leave blank to auto-derive from policy name
                    </span>
                  </Label>
                  <Input
                    placeholder={derivedRepoId ?? "username/eval_dataset"}
                    value={slot.repoId}
                    onChange={(e) => updateSlot(slot.id, { repoId: e.target.value })}
                    disabled={isRunning}
                    className="h-8 text-sm"
                  />
                  {derivedRepoId && (
                    <p className="text-xs text-muted-foreground">
                      Will save to{" "}
                      <code className="rounded bg-muted px-1 py-0.5 font-mono">
                        {derivedRepoId}
                      </code>
                    </p>
                  )}
                  {showRepoWarning && (
                    <p className="text-xs text-amber-600 dark:text-amber-400">
                      <AlertTriangle className="inline h-3 w-3 mr-1 -mt-0.5" />
                      This repo ID was used in a previous run. The old local cache
                      will be cleared automatically.
                    </p>
                  )}
                </div>
              </div>
            );
          })}

          {/* Add slot */}
          <button
            type="button"
            disabled={isRunning || slots.length >= 8}
            onClick={() => setSlots((prev) => [...prev, makeSlot()])}
            className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-dashed py-2 text-sm text-muted-foreground hover:border-primary/50 hover:text-foreground transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
          >
            <Plus className="h-3.5 w-3.5" />
            Add another model
          </button>
        </div>

        <Separator />

        {/* ── Shared settings ── */}
        <div className="space-y-4">
          <div className="space-y-1.5">
            <Label htmlFor="inference-task">Task Description</Label>
            <Input
              id="inference-task"
              placeholder="Use the same task description as during training"
              value={config.task}
              onChange={(e) => updateConfig({ task: e.target.value })}
              disabled={isRunning}
            />
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <Label htmlFor="inf-episodes">Episodes per Model</Label>
              <Input
                id="inf-episodes"
                type="number"
                min={1}
                value={config.numEpisodes || ""}
                onChange={(e) =>
                  updateConfig({ numEpisodes: parseInt(e.target.value) || 0 })
                }
                className={config.numEpisodes < 1 ? "border-red-500" : ""}
                disabled={isRunning}
              />
              {config.numEpisodes < 1 && (
                <p className="text-xs text-red-500">Must be at least 1</p>
              )}
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="inf-episode-time">Episode Time (s)</Label>
              <Input
                id="inf-episode-time"
                type="number"
                min={1}
                value={config.episodeTimeS || ""}
                onChange={(e) =>
                  updateConfig({ episodeTimeS: parseInt(e.target.value) || 0 })
                }
                className={config.episodeTimeS < 1 ? "border-red-500" : ""}
                disabled={isRunning}
              />
              {config.episodeTimeS < 1 && (
                <p className="text-xs text-red-500">Must be at least 1</p>
              )}
            </div>
          </div>

          <div className="flex items-center gap-3">
            <Switch
              id="inf-display-data"
              checked={config.displayData}
              onCheckedChange={(checked) => updateConfig({ displayData: checked })}
              disabled={isRunning}
            />
            <Label htmlFor="inf-display-data">Display data during inference</Label>
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="max-relative-target">
              Motor Speed Cap{" "}
              <span className="text-xs font-normal text-muted-foreground">
                — max degrees per joint per control step (leave blank for policy natural speed)
              </span>
            </Label>
            <Input
              id="max-relative-target"
              type="number"
              min={0.1}
              step={0.5}
              placeholder="uncapped"
              value={config.maxRelativeTarget ?? ""}
              onChange={(e) =>
                updateConfig({
                  maxRelativeTarget: e.target.value === "" ? null : parseFloat(e.target.value),
                })
              }
              disabled={isRunning}
              className="w-40"
            />
            {config.maxRelativeTarget !== null && config.maxRelativeTarget > 0 && (
              <p className="text-xs text-muted-foreground">
                Max ~{Math.round(config.maxRelativeTarget * 30)}°/s per joint at 30 fps.
                {config.maxRelativeTarget < 2 && (
                  <span className="text-amber-600 ml-1">
                    Very low — robot will move slowly and may lag behind the policy.
                  </span>
                )}
              </p>
            )}
          </div>
        </div>

        <Separator />

        {/* ── Queue / running status ── */}
        {(isRunning || (queueActive && starting)) && (
          <div className="flex items-center gap-3 rounded-lg border border-blue-200 dark:border-blue-900 p-4">
            <Bot className="h-5 w-5 text-blue-500 shrink-0 animate-pulse" />
            <div className="flex-1">
              <p className="text-sm font-medium">
                {queueActive
                  ? `Running model ${currentSlotIdx + 1} of ${filledSlots.length}`
                  : "Policy is controlling the robot"}
              </p>
              <p className="text-xs text-muted-foreground mt-0.5">
                {queueActive
                  ? "Next model will start automatically when this one finishes."
                  : "The robot is running autonomously. Press Stop when done."}
              </p>
            </div>
          </div>
        )}

        {/* ── Start / Stop ── */}
        <div className="space-y-2">
          {filledSlots.length > 1 && !isRunning && !queueActive && !errorMsg && (
            <p className="text-xs text-muted-foreground">
              <span className="font-medium">Sequential</span> — separate robot connections, environment resets between models.{" "}
              <span className="font-medium">Pipeline</span> — single connection, no reset; robot flows directly from one sub-task to the next.
            </p>
          )}
        </div>
        <div className="flex items-center gap-2">
          {!isRunning && !queueActive && !errorMsg && (
            <Button onClick={handleStart} disabled={starting || !canStart}>
              {starting ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <Play className="mr-2 h-4 w-4" />
              )}
              {starting
                ? "Starting..."
                : filledSlots.length > 1
                ? `Run ${filledSlots.length} Models`
                : "Run Inference"}
            </Button>
          )}
          {canPipeline && !isRunning && !queueActive && !errorMsg && (
            <Button
              variant="outline"
              onClick={handleStartPipeline}
              disabled={starting}
            >
              {starting ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <Play className="mr-2 h-4 w-4" />
              )}
              Run as Pipeline
            </Button>
          )}
          {(isRunning || queueActive) && (
            <Button
              variant="outline"
              onClick={handleStop}
              disabled={stopping || (starting && !isRunning)}
            >
              {stopping ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <Square className="mr-2 h-4 w-4" />
              )}
              {stopping ? "Stopping..." : starting && !isRunning ? "Starting..." : "Stop"}
            </Button>
          )}
        </div>

        {/* ── Error state ── */}
        {errorMsg && (
          <div className="flex items-center gap-3 rounded-lg border border-red-200 bg-red-50 p-4 dark:border-red-900 dark:bg-red-950">
            <XCircle className="h-5 w-5 text-red-600 dark:text-red-400 shrink-0" />
            <div className="flex-1">
              <p className="text-sm font-medium text-red-800 dark:text-red-200">
                Inference failed
              </p>
              <p className="text-xs text-red-600 dark:text-red-400 mt-0.5">
                {errorMsg}
              </p>
            </div>
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setErrorMsg(null);
                setShowLogs(false);
              }}
            >
              Dismiss
            </Button>
          </div>
        )}

        {/* ── Live camera + motor feeds ── */}
        {isRunning && config.displayData && (
          <div className="space-y-3">
            {selectedCameraFeeds.length > 0 && (
              <CameraFeedPanel cameras={selectedCameraFeeds} />
            )}
            <MotorPanel motors={motors} motorOrder={motorOrder} frequency={frequency} />
          </div>
        )}

        {/* ── Collapsible terminal logs ── */}
        {hasLogs && (
          <div>
            <button
              type="button"
              onClick={() => setShowLogs(!showLogs)}
              className="flex items-center gap-1.5 text-xs text-muted-foreground hover:text-foreground transition-colors"
            >
              {showLogs ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
              {showLogs ? "Hide Logs" : "Show Logs"}
              <span className="text-muted-foreground/60">({logs.length} lines)</span>
            </button>
            {showLogs && (
              <div className="mt-2">
                <LogViewer
                  logs={logs}
                  isConnected={isConnected}
                  onClear={clearLogs}
                  maxHeight="300px"
                />
              </div>
            )}
          </div>
        )}
      </div>
    </StepCard>
  );
}
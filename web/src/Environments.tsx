import {
  ArrowUp,
  Check,
  CheckCircle,
  Clock,
  Copy,
  EmptyPage,
  Folder,
  InfoCircle,
  Play,
  Plus,
  Refresh,
  TerminalTag,
  WarningCircle,
  WarningTriangle,
  Xmark,
} from "iconoir-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  api,
  type EnvCheck,
  type EnvDirEntry,
  type EnvDirs,
  type EnvInfo,
  type EnvJob,
  type EnvPlan,
  type EnvPreset,
  type EnvRequest,
  type EnvRoot,
  type EnvTool,
  type EnvToolsResponse,
  extractErrorProblems,
  formatErrorDetail,
  isErrorStatus,
} from "./api";
import { fmtDuration, fmtTime } from "./format";
import { useSettings } from "./settings";
import { Section, StateBadge, Status } from "./ui";

const ENV_NAME_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
const MAX_LOG_LINES = 2000;
// One request returns at most 500 lines. This many pages hold more lines than
// the page keeps, so it is only a guard against asking for ever.
const MAX_LOG_PAGES = 40;
// Characters no shell reads anything into.
const PLAIN_ARGUMENT_RE = /^[A-Za-z0-9_\-./\\:=+,@~]*$/;
const STORE_PLACEHOLDER = "<store>";

/**
 * Join an argument list for showing a step. An argument that holds anything a
 * shell would act on, such as the `>` of `numpy>=2`, is put in quotes.
 *
 * This is for reading. The command to copy is `command_text` of a plan, which
 * the server quotes for the shells of its platform.
 */
export function formatArgv(argv: unknown): string {
  if (!Array.isArray(argv)) return "";
  return argv
    .map((arg) => {
      const text = String(arg ?? "");
      // `<store>` stands for the store directory and is shown as it is.
      const rest = text.startsWith(STORE_PLACEHOLDER) ? text.slice(STORE_PLACEHOLDER.length) : text;
      const plain = text !== "" && PLAIN_ARGUMENT_RE.test(rest);
      return plain ? text : `"${text.replace(/"/g, '\\"')}"`;
    })
    .join(" ");
}

/**
 * The packages typed into the form, one per line or separated by spaces. A
 * comma after a package is dropped, so `einops, rich` is two packages; a comma
 * inside one stays, so `numpy>=1.26,<2` and `name[a,b]` are one each.
 */
export function splitPackages(input: string): string[] {
  return input
    .split(/\s+/)
    .map((word) => word.replace(/^,+|,+$/g, ""))
    .filter(Boolean);
}

/** `3.14` from `3.14.2`: the version of a Python as the form offers it. */
function majorMinor(version: string | null | undefined): string | null {
  const match = typeof version === "string" ? /^(\d+\.\d+)/.exec(version) : null;
  return match ? match[1] : null;
}

function byMinorVersion(a: string, b: string): number {
  return Number(a.split(".")[1] ?? 0) - Number(b.split(".")[1] ?? 0);
}

/** A name for one row of the list of environments: two rows can share `name`. */
function envRowKey(env: EnvInfo): string {
  return `${env.managed ? "env" : "backend"}:${env.name}`;
}

function isJobActive(job: EnvJob | null | undefined): boolean {
  return Boolean(job && (job.state === "queued" || job.state === "running"));
}

function unwrapJob(payload: { job?: EnvJob } | EnvJob | null | undefined): EnvJob | null {
  if (!payload || typeof payload !== "object") return null;
  if ("job" in payload && payload.job && typeof payload.job === "object") {
    return payload.job;
  }
  if ("id" in payload && typeof payload.id === "string") {
    return payload as EnvJob;
  }
  return null;
}

function normalizePathPart(part: string): string {
  return part
    .trim()
    .replace(/\\/g, "/")
    .replace(/^\/+|\/+$/g, "");
}

function joinRelativePath(base: string, child: string): string {
  const cleanBase = normalizePathPart(base);
  const cleanChild = normalizePathPart(child);
  if (cleanBase && cleanChild) return `${cleanBase}/${cleanChild}`;
  return cleanBase || cleanChild;
}

export function Environments() {
  const { setScope } = useSettings();

  useEffect(() => {
    setScope(null);
  }, [setScope]);

  // --- Initial data: tools, known environments, and jobs ---------------------
  const [toolsData, setToolsData] = useState<EnvToolsResponse | null>(null);
  const [toolsLoading, setToolsLoading] = useState(true);
  const [toolsError, setToolsError] = useState<unknown>(null);

  const [envsList, setEnvsList] = useState<EnvInfo[]>([]);
  const [envsLoading, setEnvsLoading] = useState(true);
  const [envsError, setEnvsError] = useState<string | null>(null);

  const [recentJobs, setRecentJobs] = useState<EnvJob[]>([]);
  const [jobsError, setJobsError] = useState<string | null>(null);

  // --- Form state ------------------------------------------------------------
  const [tool, setTool] = useState<string>("venv");
  const [name, setName] = useState<string>("env");
  const [root, setRoot] = useState<string>("store");
  const [browsedPath, setBrowsedPath] = useState<string>("");
  const [newFolder, setNewFolder] = useState<string>("");
  const [pythonVersion, setPythonVersion] = useState<string>("3.12");
  // Once the user has picked a version, a change of tool no longer changes it.
  const pythonChosenRef = useRef<boolean>(false);
  const [torchPreset, setTorchPreset] = useState<string>("none");
  const [extraPackagesInput, setExtraPackagesInput] = useState<string>("");
  const [registerAs, setRegisterAs] = useState<string>("");
  const [startProject, setStartProject] = useState<boolean>(false);
  const [projectName, setProjectName] = useState<string>("");

  // --- Directory picker state (for workspace roots) -------------------------
  const [dirsData, setDirsData] = useState<EnvDirs | null>(null);
  const [dirsLoading, setDirsLoading] = useState<boolean>(false);
  const [dirsError, setDirsError] = useState<string | null>(null);

  // --- Plan preview state ----------------------------------------------------
  const [plan, setPlan] = useState<EnvPlan | null>(null);
  const [planLoading, setPlanLoading] = useState<boolean>(false);
  const [planProblems, setPlanProblems] = useState<string[]>([]);
  const planSeqRef = useRef<number>(0);

  // --- Read-only command copy state -----------------------------------------
  const [copiedCommand, setCopiedCommand] = useState<boolean>(false);
  const commandPreRef = useRef<HTMLPreElement | null>(null);

  // --- Environment check state (per row of the list, see `envRowKey`) ---------
  const [checkingByEnv, setCheckingByEnv] = useState<Record<string, boolean>>({});
  const [checkResultByEnv, setCheckResultByEnv] = useState<Record<string, EnvCheck>>({});
  const [checkErrorByEnv, setCheckErrorByEnv] = useState<Record<string, string>>({});

  // --- Active / inspected job & log polling state ----------------------------
  const [activeJob, setActiveJob] = useState<EnvJob | null>(null);
  const [startingJob, setStartingJob] = useState<boolean>(false);
  const [cancellingJob, setCancellingJob] = useState<boolean>(false);
  const [jobActionError, setJobActionError] = useState<string[]>([]);
  const [logLines, setLogLines] = useState<string[]>([]);
  const logNextRef = useRef<number>(0);
  const logJobIdRef = useRef<string | null>(null);
  // Requests for the log run one after the other, each from where the last got to.
  const logQueueRef = useRef<Promise<void>>(Promise.resolve());
  // Counts the times the log on show was reset: an answer from before is dropped.
  const logEpochRef = useRef<number>(0);
  const logPreRef = useRef<HTMLPreElement | null>(null);
  const stickToBottomRef = useRef<boolean>(true);
  const initializedSelectionRef = useRef<boolean>(false);

  const loadEnvs = useCallback(async () => {
    setEnvsLoading(true);
    setEnvsError(null);
    try {
      const res = await api.envs();
      const raw = Array.isArray(res?.envs) ? res.envs : Array.isArray(res) ? (res as EnvInfo[]) : [];
      setEnvsList(raw);
    } catch (reason: unknown) {
      if (!isErrorStatus(reason, 404)) {
        setEnvsError(reason instanceof Error ? reason.message : String(reason));
      }
    } finally {
      setEnvsLoading(false);
    }
  }, []);

  const loadJobs = useCallback(async (pickRunningOnOpen = false) => {
    setJobsError(null);
    try {
      const res = await api.envJobs();
      const list = Array.isArray(res?.jobs) ? res.jobs : Array.isArray(res) ? (res as EnvJob[]) : [];
      setRecentJobs(list);
      if (pickRunningOnOpen) {
        const running = list.find((j) => j && (j.state === "queued" || j.state === "running")) ?? null;
        if (running) {
          setActiveJob((prev) => prev ?? running);
        }
      }
    } catch (reason: unknown) {
      if (!isErrorStatus(reason, 404)) {
        setJobsError(reason instanceof Error ? reason.message : String(reason));
      }
    }
  }, []);

  // Load tools, known environments, and existing jobs on mount.
  useEffect(() => {
    let cancelled = false;
    setToolsLoading(true);
    setToolsError(null);

    api
      .envTools()
      .then((data) => {
        if (cancelled) return;
        setToolsData(data);
        if (!initializedSelectionRef.current) {
          initializedSelectionRef.current = true;
          const toolsArr = Array.isArray(data?.tools) ? data.tools : [];
          const firstAvailTool = toolsArr.find((t) => t?.available)?.name ?? toolsArr[0]?.name ?? "venv";
          setTool(firstAvailTool);

          const pyVersions = Array.isArray(data?.python_versions) ? data.python_versions : [];
          const defPy =
            typeof data?.default_python === "string" && data.default_python
              ? data.default_python
              : (pyVersions[0] ?? "3.12");
          setPythonVersion(defPy);

          const presetsArr = Array.isArray(data?.presets) ? data.presets : [];
          const firstAvailPreset = presetsArr.find((p) => p?.available)?.name ?? presetsArr[0]?.name ?? "none";
          setTorchPreset(firstAvailPreset);

          const rootsArr = Array.isArray(data?.roots) ? data.roots : [];
          const defaultRoot = rootsArr.find((r) => r?.id === "store")?.id ?? rootsArr[0]?.id ?? "store";
          setRoot(defaultRoot);
        }
      })
      .catch((reason: unknown) => {
        if (cancelled) return;
        setToolsError(reason);
      })
      .finally(() => {
        if (!cancelled) setToolsLoading(false);
      });

    void loadEnvs();
    void loadJobs(true);

    return () => {
      cancelled = true;
    };
  }, [loadEnvs, loadJobs]);

  // --- Derived lists with defensive guards -----------------------------------
  const tools = useMemo<EnvTool[]>(
    () => (Array.isArray(toolsData?.tools) ? toolsData.tools : []),
    [toolsData],
  );
  const presets = useMemo<EnvPreset[]>(
    () => (Array.isArray(toolsData?.presets) ? toolsData.presets : []),
    [toolsData],
  );
  // venv builds on a Python that is installed already. The one the server can
  // always offer is its own, which the `venv` tool's version names.
  const venvPython = useMemo<string | null>(
    () => majorMinor(tools.find((t) => t.name === "venv")?.version),
    [tools],
  );
  const defaultPython =
    typeof toolsData?.default_python === "string" && toolsData.default_python ? toolsData.default_python : "3.12";
  const pythonVersions = useMemo<string[]>(() => {
    const listed = Array.isArray(toolsData?.python_versions) ? [...toolsData.python_versions] : [];
    if (venvPython && !listed.includes(venvPython)) {
      listed.push(venvPython);
      listed.sort(byMinorVersion);
    }
    return listed;
  }, [toolsData, venvPython]);
  const roots = useMemo<EnvRoot[]>(
    () =>
      Array.isArray(toolsData?.roots) && toolsData.roots.length > 0
        ? toolsData.roots
        : [{ id: "store", label: "<store>/envs" }],
    [toolsData],
  );
  const backends = useMemo<string[]>(
    () => (Array.isArray(toolsData?.backends) ? toolsData.backends : []),
    [toolsData],
  );
  const maxPackages =
    typeof toolsData?.limits?.max_packages === "number" && toolsData.limits.max_packages > 0
      ? toolsData.limits.max_packages
      : 40;
  const actionsOn = Boolean(toolsData?.actions);

  const selectedPreset = useMemo<EnvPreset | null>(
    () => presets.find((p) => p.name === torchPreset) ?? null,
    [presets, torchPreset],
  );
  const selectedRoot = useMemo<EnvRoot | null>(
    () => roots.find((r) => r.id === root) ?? roots[0] ?? null,
    [roots, root],
  );

  // The extra packages, one per line or separated by spaces. Not split at every
  // comma: `numpy>=1.26,<2` and `name[a,b]` are one requirement each.
  const parsedPackages = useMemo<string[]>(() => splitPackages(extraPackagesInput), [extraPackagesInput]);

  // Until the user picks a version, it follows the tool as on the command
  // line: venv builds on the Python the dashboard itself runs on, which is the
  // one the server is sure to have; every other tool fetches the default.
  useEffect(() => {
    if (!toolsData || pythonChosenRef.current) return;
    setPythonVersion(tool === "venv" && venvPython ? venvPython : defaultPython);
  }, [toolsData, tool, venvPython, defaultPython]);

  // Resolved relative path under the selected root.
  const resolvedPath = useMemo<string>(() => {
    if (root === "store") return "";
    return joinRelativePath(browsedPath, newFolder);
  }, [root, browsedPath, newFolder]);

  // Build the current request payload for /api/envs/plan and /api/envs/jobs.
  const envRequest = useMemo<EnvRequest>(
    () => ({
      name: name.trim(),
      tool,
      python: pythonVersion,
      torch: torchPreset,
      packages: parsedPackages,
      root,
      path: resolvedPath,
      register_as: registerAs ? registerAs : null,
      project: startProject ? { name: projectName.trim() } : null,
    }),
    [name, tool, pythonVersion, torchPreset, parsedPackages, root, resolvedPath, registerAs, startProject, projectName],
  );

  // --- Client-side validation checks -----------------------------------------
  const nameValid = ENV_NAME_RE.test(name.trim());
  const tooManyPackages = parsedPackages.length > maxPackages;
  const selectedToolObj = tools.find((t) => t.name === tool);
  const selectedToolAvailable = selectedToolObj ? selectedToolObj.available : tools.length === 0;

  // --- Directory picker fetching for workspace roots -------------------------
  useEffect(() => {
    if (!toolsData || root === "store") {
      setDirsData(null);
      setDirsError(null);
      setDirsLoading(false);
      return;
    }
    let cancelled = false;
    setDirsLoading(true);
    setDirsError(null);
    api
      .envDirs(root, browsedPath)
      .then((res) => {
        if (!cancelled) setDirsData(res);
      })
      .catch((reason: unknown) => {
        if (!cancelled) setDirsError(formatErrorDetail(reason));
      })
      .finally(() => {
        if (!cancelled) setDirsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [toolsData, root, browsedPath]);

  // --- Debounced Plan preview (400 ms after last change) ---------------------
  useEffect(() => {
    if (!toolsData) return;
    planSeqRef.current += 1;
    const seq = planSeqRef.current;
    setCopiedCommand(false);
    // From this moment the plan on show is the plan of an earlier request.
    // Create and Copy wait until the one for this request has arrived.
    setPlanLoading(true);

    const timer = window.setTimeout(() => {
      api
        .envPlan(envRequest)
        .then((res) => {
          if (seq !== planSeqRef.current) return;
          setPlan(res);
          setPlanProblems([]);
        })
        .catch((reason: unknown) => {
          if (seq !== planSeqRef.current) return;
          setPlan(null);
          if (isErrorStatus(reason, 400)) {
            setPlanProblems(extractErrorProblems(reason));
          } else {
            setPlanProblems([formatErrorDetail(reason)]);
          }
        })
        .finally(() => {
          if (seq === planSeqRef.current) {
            setPlanLoading(false);
          }
        });
    }, 400);

    return () => {
      window.clearTimeout(timer);
    };
  }, [toolsData, envRequest]);

  // --- Job log & status polling (1s interval while queued or running) --------
  const activeJobId = activeJob?.id ?? null;
  const activeJobRunning = isJobActive(activeJob);

  // Fetch the log of the job on show from where the page has got to: one page
  // of it, or with `toTheEnd` page after page until the server says that the
  // last line has been handed out (`done`) or has nothing more for now.
  //
  // A page is at most 500 lines, and the last lines of a failed job are the
  // ones that say what failed, so an ended job is always read to the end. The
  // page keeps the last MAX_LOG_LINES lines. Given the job's line count
  // (`total`), lines that would be dropped again are not fetched at all.
  const fetchLog = useCallback((jobId: string, toTheEnd: boolean, total?: number): Promise<void> => {
    const run = async () => {
      const epoch = logEpochRef.current;
      const current = () => logJobIdRef.current === jobId && logEpochRef.current === epoch;
      if (!current()) return;
      if (typeof total === "number" && total - logNextRef.current > MAX_LOG_LINES) {
        logNextRef.current = total - MAX_LOG_LINES;
        setLogLines([]);
      }
      for (let page = 0; page < MAX_LOG_PAGES; page += 1) {
        const before = logNextRef.current;
        const res = await api.envJobLog(jobId, before).catch(() => null);
        // Another job is on show by now, or this one was opened anew: not its lines.
        if (!res || !current()) return;
        const incoming = Array.isArray(res.lines) ? res.lines.map(String) : [];
        logNextRef.current = typeof res.next === "number" ? res.next : before + incoming.length;
        if (incoming.length > 0) {
          setLogLines((prev) => {
            const combined = [...prev, ...incoming];
            return combined.length > MAX_LOG_LINES ? combined.slice(combined.length - MAX_LOG_LINES) : combined;
          });
        }
        if (!toTheEnd || res.done === true || logNextRef.current <= before) return;
      }
    };
    // One after the other, so that no two requests ask for the same lines.
    const queued = logQueueRef.current.then(run, run);
    logQueueRef.current = queued;
    return queued;
  }, []);

  // Start the log anew when another job is put on show, and read what there is
  // of it: for a job that has ended, all of it to its last line.
  const activeJobLogLines = activeJob?.log_lines;
  useEffect(() => {
    if (activeJobId === logJobIdRef.current) return;
    logJobIdRef.current = activeJobId;
    logEpochRef.current += 1;
    logNextRef.current = 0;
    stickToBottomRef.current = true;
    setLogLines([]);
    if (activeJobId) {
      void fetchLog(activeJobId, true, activeJobLogLines);
    }
    // Only a change of job starts the log anew, not each new count of its lines.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeJobId, fetchLog]);

  useEffect(() => {
    if (!activeJobId || !activeJobRunning) return;
    let cancelled = false;
    let busy = false;

    const pollOnce = async () => {
      if (cancelled || busy) return;
      busy = true;
      try {
        const [, jobRes] = await Promise.all([
          fetchLog(activeJobId, false),
          api.envJob(activeJobId).catch(() => null),
        ]);
        if (cancelled || logJobIdRef.current !== activeJobId) return;

        const updatedJob = unwrapJob(jobRes);
        if (updatedJob) {
          setActiveJob(updatedJob);
          setRecentJobs((prev) => {
            const exists = prev.some((j) => j.id === updatedJob.id);
            if (!exists) return [updatedJob, ...prev];
            return prev.map((j) => (j.id === updatedJob.id ? updatedJob : j));
          });

          if (!isJobActive(updatedJob)) {
            // The job has ended: read the rest of its log, however many pages
            // that is. Showing the ended job stops this polling (`cancelled`
            // turns true while the requests are under way), so `fetchLog`
            // goes by the job on show, not by this effect.
            await fetchLog(activeJobId, true, updatedJob.log_lines);
          }
        }
      } finally {
        busy = false;
      }
    };

    const timer = window.setInterval(() => {
      void pollOnce();
    }, 1000);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJobId, activeJobRunning]);

  // The polling above follows the job on show only. While another listed job
  // is still under way (the user opened an older one), the list is asked for
  // again every two seconds, so that its row and the Create button do not
  // stay "running" after it has ended.
  const otherJobActive = recentJobs.some((j) => isJobActive(j) && j.id !== activeJobId);
  useEffect(() => {
    if (!otherJobActive) return undefined;
    const timer = window.setInterval(() => {
      void loadJobs(false);
    }, 2000);
    return () => {
      window.clearInterval(timer);
      // It has ended, or is on show now: either way the environments may have changed.
      void loadEnvs();
    };
  }, [otherJobActive, loadJobs, loadEnvs]);

  // When the job on show ends, the environments and the jobs listed around it
  // have changed: load both again. This is an effect of its own because the
  // polling above is torn down at the very moment the job is seen to have ended.
  const activeJobState = activeJob?.state ?? null;
  const previousJobStateRef = useRef<string | null>(null);
  useEffect(() => {
    const before = previousJobStateRef.current;
    previousJobStateRef.current = activeJobState;
    const wasActive = before === "queued" || before === "running";
    const isActive = activeJobState === "queued" || activeJobState === "running";
    if (wasActive && activeJobState && !isActive) {
      void loadEnvs();
      void loadJobs(false);
    }
  }, [activeJobState, loadEnvs, loadJobs]);

  // Keep the job log scrolled to the end unless the user scrolled up.
  useEffect(() => {
    const el = logPreRef.current;
    if (el && stickToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [logLines]);

  const handleLogScroll = () => {
    const el = logPreRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    stickToBottomRef.current = distanceFromBottom <= 24;
  };

  // --- Handlers --------------------------------------------------------------
  // The result is kept per row, not per name: an environment the tracker made
  // and a backend entry set up by hand can carry the same name.
  const handleCheckEnv = async (envName: string, rowKey: string) => {
    if (!actionsOn || checkingByEnv[rowKey]) return;
    setCheckingByEnv((prev) => ({ ...prev, [rowKey]: true }));
    setCheckErrorByEnv((prev) => {
      const next = { ...prev };
      delete next[rowKey];
      return next;
    });
    try {
      const res = await api.envCheck(envName);
      setCheckResultByEnv((prev) => ({ ...prev, [rowKey]: res }));
    } catch (reason: unknown) {
      setCheckErrorByEnv((prev) => ({ ...prev, [rowKey]: formatErrorDetail(reason) }));
    } finally {
      setCheckingByEnv((prev) => ({ ...prev, [rowKey]: false }));
    }
  };

  const handleCreateJob = async () => {
    if (!actionsOn || startingJob || activeJobRunning) return;
    setStartingJob(true);
    setJobActionError([]);
    try {
      const res = await api.envStartJob(envRequest);
      const createdJob = unwrapJob(res);
      if (createdJob) {
        logJobIdRef.current = null;
        setActiveJob(createdJob);
        setRecentJobs((prev) => [createdJob, ...prev.filter((j) => j.id !== createdJob.id)]);
      }
      void loadJobs(false);
    } catch (reason: unknown) {
      if (isErrorStatus(reason, 400)) {
        setJobActionError(extractErrorProblems(reason));
      } else {
        setJobActionError([formatErrorDetail(reason)]);
      }
    } finally {
      setStartingJob(false);
    }
  };

  const handleCancelJob = async (jobId: string) => {
    if (!actionsOn || cancellingJob) return;
    setCancellingJob(true);
    setJobActionError([]);
    try {
      const res = await api.envCancelJob(jobId);
      const updated = unwrapJob(res);
      if (updated) {
        setActiveJob(updated);
        setRecentJobs((prev) => prev.map((j) => (j.id === updated.id ? updated : j)));
        if (!isJobActive(updated)) {
          // Showing the ended job stops the polling, so the end of its log,
          // the line that says it was cancelled included, is read here.
          void fetchLog(updated.id, true, updated.log_lines);
        }
      }
      void loadJobs(false);
    } catch (reason: unknown) {
      setJobActionError([formatErrorDetail(reason)]);
    } finally {
      setCancellingJob(false);
    }
  };

  // The command as the page shows it, quoted for reading.
  const commandForReading = useMemo(
    () => (Array.isArray(plan?.command) && plan.command.length > 0 ? formatArgv(plan.command) : ""),
    [plan],
  );
  // The command to copy is the server's own line, quoted for the shells of its
  // platform. Null means that no quoting is safe in all of them: the command is
  // then shown to read and typed by hand, and no Copy is offered. A server that
  // sends no such line is older than this page, which then quotes by itself.
  const commandUnsafeToPaste = plan !== null && plan.command_text === null;
  const commandText =
    typeof plan?.command_text === "string" ? plan.command_text : commandUnsafeToPaste ? "" : commandForReading;

  const selectCommandElementText = () => {
    const el = commandPreRef.current;
    if (!el || typeof window === "undefined") return;
    const selection = window.getSelection?.();
    if (!selection) return;
    const range = document.createRange();
    range.selectNodeContents(el);
    selection.removeAllRanges();
    selection.addRange(range);
  };

  const handleCopyCommand = async () => {
    if (!commandText) return;
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(commandText);
        setCopiedCommand(true);
        return;
      } catch {
        // Fall back to selecting the command text in the DOM.
      }
    }
    selectCommandElementText();
    setCopiedCommand(true);
  };

  const handleRootChange = (nextRoot: string) => {
    setRoot(nextRoot);
    setBrowsedPath("");
    setNewFolder("");
  };

  const handleDirUp = () => {
    if (dirsData && dirsData.parent !== null && dirsData.parent !== undefined) {
      setBrowsedPath(dirsData.parent);
      return;
    }
    const parts = browsedPath.split("/").filter(Boolean);
    parts.pop();
    setBrowsedPath(parts.join("/"));
  };

  const handleDirEnter = (dirName: string) => {
    setBrowsedPath((prev) => joinRelativePath(prev, dirName));
  };

  // If GET api/envs/tools fails with 404, the server is older than this page:
  // show one line saying so and nothing else.
  if (toolsError && isErrorStatus(toolsError, 404)) {
    return (
      <main>
        <div className="notice">
          <InfoCircle className="icon" aria-hidden="true" /> This server is older than the Environments page and does
          not support environment management.
        </div>
      </main>
    );
  }

  const anyJobRunning = activeJobRunning || recentJobs.some((j) => isJobActive(j));
  const createDisabled =
    !actionsOn ||
    startingJob ||
    anyJobRunning ||
    planLoading ||
    !plan ||
    planProblems.length > 0 ||
    !nameValid ||
    tooManyPackages ||
    !selectedToolAvailable ||
    (startProject && !projectName.trim());

  const dirsList: EnvDirEntry[] = Array.isArray(dirsData?.dirs) ? dirsData.dirs : [];
  const planSteps = Array.isArray(plan?.steps) ? plan.steps : [];
  const planWarnings = Array.isArray(plan?.warnings) ? plan.warnings : [];
  const activeJobSteps = Array.isArray(activeJob?.steps) ? activeJob.steps : [];

  return (
    <main className="environments-page">
      <div className="run-head">
        <div className="run-title">
          <h1>Environments</h1>
          {toolsData && (
            <span className={`badge ${actionsOn ? "state-done" : "state-stale"}`}>
              {actionsOn ? "actions enabled" : "read-only"}
            </span>
          )}
        </div>
        <div className="run-actions">
          <button
            type="button"
            onClick={() => {
              void loadEnvs();
              void loadJobs(false);
            }}
          >
            <Refresh className="icon" aria-hidden="true" />
            Refresh
          </button>
        </div>
      </div>

      <Status
        loading={toolsLoading && !toolsData}
        error={toolsError ? (toolsError instanceof Error ? toolsError.message : String(toolsError)) : null}
      />

      {/* 1. Known environments */}
      <Section title="Known environments">
        <Status loading={envsLoading && envsList.length === 0} error={envsError} />
        {!envsLoading && envsList.length === 0 && !envsError && (
          <div className="notice">
            <EmptyPage className="icon" aria-hidden="true" /> No environments registered yet. Create one below or
            configure <code>backends.environments</code> in your settings.
          </div>
        )}
        {envsList.length > 0 && (
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Tool / kind</th>
                  <th>Location</th>
                  <th>Python</th>
                  <th>PyTorch preset</th>
                  <th>Backends</th>
                  <th>Directory</th>
                  <th>Check</th>
                </tr>
              </thead>
              <tbody>
                {envsList.map((env) => {
                  const envBackends = Array.isArray(env.backends) ? env.backends : [];
                  const rowKey = envRowKey(env);
                  const checking = Boolean(checkingByEnv[rowKey]);
                  const checkRes = checkResultByEnv[rowKey];
                  const checkErr = checkErrorByEnv[rowKey];
                  const toolOrKind =
                    env.tool && env.kind && env.tool !== env.kind
                      ? `${env.tool} (${env.kind})`
                      : (env.tool ?? env.kind ?? "–");
                  return (
                    <tr key={rowKey}>
                      <td>
                        <strong>{env.name}</strong>{" "}
                        {!env.managed && (
                          <span className="chip off" title="Configured in settings by hand">
                            unmanaged
                          </span>
                        )}
                      </td>
                      <td className="mono small">{toolOrKind}</td>
                      <td className="mono small">{env.location || "–"}</td>
                      <td className="mono small">{env.python ?? "–"}</td>
                      <td>{env.torch ?? "–"}</td>
                      <td>
                        {envBackends.length > 0 ? (
                          <span className="flags">
                            {envBackends.map((b) => (
                              <span key={b} className={`chip backend-${b}`}>
                                {b}
                              </span>
                            ))}
                          </span>
                        ) : (
                          <span className="muted">–</span>
                        )}
                      </td>
                      <td>
                        <span className={`chip ${env.exists ? "ok" : "warn"}`}>
                          {env.exists ? "exists" : "missing"}
                        </span>
                      </td>
                      <td className="env-check-cell">
                        <div className="env-check-inline">
                          <button
                            type="button"
                            disabled={!actionsOn || checking}
                            title={
                              !actionsOn
                                ? "Actions are off: start the dashboard with tt serve --allow-actions to check environments"
                                : `Check Python and PyTorch in ${env.name}`
                            }
                            onClick={() => {
                              void handleCheckEnv(env.name, rowKey);
                            }}
                          >
                            <Check className="icon" aria-hidden="true" />
                            {checking ? "Checking…" : "Check"}
                          </button>
                          {checkErr && (
                            <span className="chip error-chip" role="status">
                              <WarningCircle className="icon" aria-hidden="true" />
                              {checkErr}
                            </span>
                          )}
                          {checkRes && (
                            <div className="env-check-details small">
                              <span className={`chip ${checkRes.ok ? "ok" : "error-chip"}`}>
                                {checkRes.ok ? "ok" : "error"}
                              </span>
                              <span className="mono">Python {checkRes.python ?? "–"}</span>
                              <span className="mono">torch {checkRes.torch ?? "none"}</span>
                              <span className="mono">
                                backend {checkRes.backend ?? "–"}
                                {checkRes.device && checkRes.device !== checkRes.backend ? ` (${checkRes.device})` : ""}
                              </span>
                              <span className={`chip ${checkRes.tracker_importable ? "ok" : "warn"}`}>
                                {checkRes.tracker_importable
                                  ? "training_tracker importable"
                                  : "training_tracker not importable"}
                              </span>
                              {checkRes.error && <span className="env-check-error">{checkRes.error}</span>}
                            </div>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      {/* 2. New environment form + Plan preview side-by-side */}
      {toolsData && (
        <div className="env-layout">
          <div className="env-form-col">
            <Section title="New environment">
              <div className="settings-grid">
                {/* Tool */}
                <div className="setting-row">
                  <div className="setting-label">
                    <div>Tool</div>
                    <div className="muted small">Package or environment manager used to build the environment.</div>
                  </div>
                  <div className="setting-control">
                    <div className="env-option-list" role="radiogroup" aria-label="Environment tool">
                      {tools.map((t) => {
                        const selected = tool === t.name;
                        return (
                          <label
                            key={t.name}
                            className={`env-option-card${selected ? " active" : ""}${!t.available ? " disabled" : ""}`}
                          >
                            <input
                              type="radio"
                              name="env-tool"
                              value={t.name}
                              checked={selected}
                              disabled={!t.available}
                              onChange={() => setTool(t.name)}
                            />
                            <span className="mono">
                              <strong>{t.name}</strong>
                            </span>
                            {t.available ? (
                              <span className="chip ok">{t.version ? `v${t.version}` : "installed"}</span>
                            ) : (
                              <span className="chip off">not installed</span>
                            )}
                            {t.site && <span className="muted small mono env-plain-site">{t.site}</span>}
                          </label>
                        );
                      })}
                    </div>
                  </div>
                </div>

                {/* Name */}
                <div className="setting-row">
                  <div className="setting-label">
                    <label htmlFor="env-name-input">Name</label>
                    <div className="muted small">1–64 letters, digits, dots, underscores, or hyphens.</div>
                  </div>
                  <div className="setting-control">
                    <input
                      id="env-name-input"
                      type="text"
                      className="mono"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder="my-env"
                    />
                    {!nameValid && (
                      <span className="env-field-hint err small">
                        Must match <code>^[A-Za-z0-9][A-Za-z0-9._-]&#123;0,63&#125;$</code>.
                      </span>
                    )}
                  </div>
                </div>

                {/* Start a new project here */}
                <div className="setting-row">
                  <div className="setting-label">
                    <div>Project scaffolding</div>
                    <div className="muted small">Optionally scaffold a new project directory with tt.toml and train.py.</div>
                  </div>
                  <div className="setting-control env-project-controls">
                    <label className="view-toggle-item">
                      <input
                        type="checkbox"
                        checked={startProject}
                        onChange={(e) => setStartProject(e.target.checked)}
                      />{" "}
                      Start a new project here
                    </label>
                    {startProject && (
                      <>
                        <label className="small">
                          Project name{" "}
                          <input
                            type="text"
                            className="mono"
                            value={projectName}
                            onChange={(e) => setProjectName(e.target.value)}
                            placeholder={name.trim() || "my-project"}
                          />
                        </label>
                        <div className="muted small env-full-line">
                          When on, the location below is the project directory and the environment goes inside it.
                        </div>
                      </>
                    )}
                  </div>
                </div>

                {/* Location */}
                <div className="setting-row">
                  <div className="setting-label">
                    <label htmlFor="env-root-select">Location</label>
                    <div className="muted small">
                      {startProject ? "Directory for the new project." : "Directory where the environment will live."}
                    </div>
                  </div>
                  <div className="setting-control env-location-controls">
                    <label className="small">
                      Root{" "}
                      <select
                        id="env-root-select"
                        value={root}
                        onChange={(e) => handleRootChange(e.target.value)}
                      >
                        {roots.map((r) => (
                          <option key={r.id} value={r.id}>
                            {r.label}
                          </option>
                        ))}
                      </select>
                    </label>

                    {root === "store" ? (
                      <div className="muted small env-full-line">
                        The environment goes to the tracker&apos;s own folder under its name (
                        <code>&lt;store&gt;/envs/{name.trim() || "<name>"}</code>).
                      </div>
                    ) : (
                      <div className="env-dir-picker">
                        <div className="env-dir-bar">
                          <button
                            type="button"
                            disabled={!browsedPath && (dirsData?.parent === null || dirsData?.parent === undefined)}
                            onClick={handleDirUp}
                            title="Go up to parent directory"
                          >
                            <ArrowUp className="icon" aria-hidden="true" />
                            Up
                          </button>
                          <span className="mono small">
                            {selectedRoot?.label ?? root}
                            {browsedPath ? `/${browsedPath}` : "/"}
                          </span>
                        </div>

                        {dirsError && (
                          <div className="notice error small">
                            <WarningCircle className="icon" aria-hidden="true" /> {dirsError}
                          </div>
                        )}

                        <div className="env-dir-list" role="region" aria-label="Workspace subdirectories">
                          {dirsLoading && <div className="muted small">Loading directories…</div>}
                          {!dirsLoading && dirsList.length === 0 && !dirsError && (
                            <div className="muted small">No subdirectories in this folder.</div>
                          )}
                          {!dirsLoading &&
                            dirsList.map((dir) => (
                              <button
                                key={dir.name}
                                type="button"
                                className="env-dir-item"
                                onClick={() => handleDirEnter(dir.name)}
                              >
                                <Folder className="icon" aria-hidden="true" />
                                <span className="mono">{dir.name}</span>
                                {dir.project && <span className="chip off">project</span>}
                              </button>
                            ))}
                        </div>
                        {dirsData?.truncated && (
                          <div className="muted small">Showing the first 500 subdirectories.</div>
                        )}

                        <div className="env-new-folder">
                          <label className="small">
                            New folder name (appended to chosen directory){" "}
                            <input
                              type="text"
                              className="mono"
                              value={newFolder}
                              onChange={(e) => setNewFolder(e.target.value)}
                              placeholder={startProject ? "my-project" : "my-env or .venv"}
                            />
                          </label>
                          <div className="muted small">
                            Target relative path:{" "}
                            <code className="mono">{resolvedPath || "(workspace root directory)"}</code>
                          </div>
                          {!startProject && tool !== "pixi" && !newFolder.trim() && (
                            <div className="muted small">
                              {tool} creates a directory of its own, so it must not exist yet: name a new folder.
                            </div>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Python version */}
                <div className="setting-row">
                  <div className="setting-label">
                    <label htmlFor="env-python-select">Python version</label>
                    <div className="muted small">Interpreter version to install in the environment.</div>
                  </div>
                  <div className="setting-control">
                    <select
                      id="env-python-select"
                      value={pythonVersion}
                      onChange={(e) => {
                        pythonChosenRef.current = true;
                        setPythonVersion(e.target.value);
                      }}
                    >
                      {pythonVersions.map((ver) => (
                        <option key={ver} value={ver}>
                          Python {ver}
                          {ver === toolsData.default_python ? " (default)" : ""}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {/* PyTorch preset */}
                <div className="setting-row">
                  <div className="setting-label">
                    <div>PyTorch preset</div>
                    <div className="muted small">Official PyTorch build for your target compute backend.</div>
                  </div>
                  <div className="setting-control env-preset-controls">
                    <div className="env-option-list" role="radiogroup" aria-label="PyTorch preset">
                      {presets.map((preset) => {
                        const selected = torchPreset === preset.name;
                        return (
                          <label
                            key={preset.name}
                            className={`env-option-card${selected ? " active" : ""}${!preset.available ? " disabled" : ""}`}
                          >
                            <input
                              type="radio"
                              name="env-torch-preset"
                              value={preset.name}
                              checked={selected}
                              disabled={!preset.available}
                              onChange={() => setTorchPreset(preset.name)}
                            />
                            <span>
                              <strong>{preset.label || preset.name}</strong>{" "}
                              <span className="muted mono small">({preset.name})</span>
                            </span>
                            {!preset.available && (
                              <span className="chip off">{preset.reason ?? "unavailable"}</span>
                            )}
                          </label>
                        );
                      })}
                    </div>

                    {selectedPreset && (
                      <div className="env-preset-detail small">
                        {selectedPreset.note && <div className="muted">{selectedPreset.note}</div>}
                        <div className="env-preset-packages">
                          <span className="muted">Packages: </span>
                          {Array.isArray(selectedPreset.packages) && selectedPreset.packages.length > 0 ? (
                            selectedPreset.packages.map((pkg) => (
                              <span key={pkg} className="chip mono">
                                {pkg}
                              </span>
                            ))
                          ) : (
                            <span className="muted">none</span>
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                </div>

                {/* Extra packages */}
                <div className="setting-row">
                  <div className="setting-label">
                    <label htmlFor="env-packages-input">Extra packages</label>
                    <div className="muted small">
                      One per line or separated by spaces (at most {maxPackages}).
                    </div>
                  </div>
                  <div className="setting-control env-packages-controls">
                    <textarea
                      id="env-packages-input"
                      rows={2}
                      className="mono env-packages-textarea"
                      value={extraPackagesInput}
                      onChange={(e) => setExtraPackagesInput(e.target.value)}
                      placeholder="einops, rich, matplotlib>=3.8"
                    />
                    <div className="env-packages-summary small">
                      <span className={`muted num ${tooManyPackages ? "env-field-hint err" : ""}`}>
                        {parsedPackages.length} / {maxPackages} packages
                      </span>
                      {tooManyPackages && (
                        <span className="env-field-hint err">
                          At most {maxPackages} extra packages can be installed at once.
                        </span>
                      )}
                    </div>
                    {parsedPackages.length > 0 && (
                      <div className="flags">
                        {parsedPackages.map((pkg, idx) => (
                          <span key={`${pkg}-${idx}`} className="chip mono">
                            {pkg}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                {/* Use for backend */}
                <div className="setting-row">
                  <div className="setting-label">
                    <label htmlFor="env-backend-select">Use for backend</label>
                    <div className="muted small">
                      Register this environment in <code>backends.environments</code> when creation succeeds.
                    </div>
                  </div>
                  <div className="setting-control">
                    <select
                      id="env-backend-select"
                      value={registerAs}
                      onChange={(e) => setRegisterAs(e.target.value)}
                    >
                      <option value="">None (do not register)</option>
                      {backends.map((b) => (
                        <option key={b} value={b}>
                          {b}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>

              {/* Actions section at bottom of form */}
              {!actionsOn ? (
                <div className="notice info env-readonly-box">
                  <div className="env-readonly-head">
                    <InfoCircle className="icon" aria-hidden="true" />{" "}
                    <strong>This dashboard was started in read-only mode.</strong>
                  </div>
                  <p className="small">
                    To create environments from this page, start the dashboard with{" "}
                    <code>tt serve --allow-actions</code>.
                  </p>
                  {commandText && (
                    <div className="env-command-copy">
                      <div className="env-command-header small muted">
                        <span>Equivalent command to run in your terminal:</span>
                        <button type="button" onClick={() => void handleCopyCommand()}>
                          {copiedCommand ? (
                            <>
                              <Check className="icon" aria-hidden="true" />
                              Copied
                            </>
                          ) : (
                            <>
                              <Copy className="icon" aria-hidden="true" />
                              Copy
                            </>
                          )}
                        </button>
                      </div>
                      <pre ref={commandPreRef} className="log small env-cmd-block">
                        {commandText}
                      </pre>
                    </div>
                  )}
                  {commandUnsafeToPaste && commandForReading && (
                    <div className="env-command-copy">
                      <div className="env-command-header small muted">
                        <span>
                          Equivalent command. It holds a character that Windows shells read differently whatever the
                          quoting, so it is not offered to copy: type it, or choose a location without such characters.
                        </span>
                      </div>
                      <pre className="log small env-cmd-block">{commandForReading}</pre>
                    </div>
                  )}
                </div>
              ) : (
                <div className="settings-actions">
                  <button
                    type="button"
                    className="primary"
                    disabled={createDisabled}
                    onClick={() => void handleCreateJob()}
                  >
                    <Plus className="icon" aria-hidden="true" />
                    {startingJob ? "Starting…" : "Create"}
                  </button>
                  {anyJobRunning && (
                    <span className="muted small">
                      <Clock className="icon" aria-hidden="true" /> A job is currently running.
                    </span>
                  )}
                </div>
              )}

              {jobActionError.length > 0 && (
                <div className="notice error">
                  <WarningCircle className="icon" aria-hidden="true" />
                  {jobActionError.length === 1 ? (
                    <span> {jobActionError[0]}</span>
                  ) : (
                    <ul className="env-problem-list">
                      {jobActionError.map((problem, idx) => (
                        <li key={idx}>{problem}</li>
                      ))}
                    </ul>
                  )}
                </div>
              )}
            </Section>
          </div>

          {/* 3. Plan preview */}
          <div className="env-plan-col">
            <Section
              title="Plan preview"
              aside={
                planLoading ? (
                  <span className="muted small">
                    <Clock className="icon" aria-hidden="true" /> Updating plan…
                  </span>
                ) : undefined
              }
            >
              {planProblems.length > 0 ? (
                <div className="notice error">
                  <WarningCircle className="icon" aria-hidden="true" /> <strong>Plan problems:</strong>
                  <ul className="env-problem-list">
                    {planProblems.map((problem, idx) => (
                      <li key={idx}>{problem}</li>
                    ))}
                  </ul>
                </div>
              ) : plan ? (
                <div className="env-plan-body">
                  <div className="env-plan-location small">
                    <span className="label">Location</span>
                    <code className="mono">{plan.location}</code>
                  </div>

                  {planWarnings.length > 0 && (
                    <div className="notice warn small">
                      <WarningTriangle className="icon" aria-hidden="true" />
                      <ul className="env-problem-list">
                        {planWarnings.map((w, idx) => (
                          <li key={idx}>{w}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <ol className="env-step-list">
                    {planSteps.map((step, index) => (
                      <li key={index} className="env-step-item">
                        <div className="env-step-header">
                          <span className="chip off mono">{step.kind}</span>
                          <span>{step.label}</span>
                        </div>
                        {step.kind === "run" ? (
                          <div className="mono small env-step-code">{formatArgv(step.argv)}</div>
                        ) : (
                          step.path && <div className="mono small muted env-step-path">{step.path}</div>
                        )}
                      </li>
                    ))}
                  </ol>
                </div>
              ) : (
                <div className="notice">
                  <Clock className="icon" aria-hidden="true" /> Preparing plan preview…
                </div>
              )}
            </Section>

            {/* 4. Active / selected job progress and log */}
            {activeJob && (
              <Section
                title={`Job: ${activeJob.request?.name ?? activeJob.id}`}
                aside={
                  <div className="controls">
                    <StateBadge state={activeJob.state} />
                    {actionsOn && isJobActive(activeJob) && (
                      <button
                        type="button"
                        disabled={cancellingJob}
                        onClick={() => void handleCancelJob(activeJob.id)}
                      >
                        <Xmark className="icon" aria-hidden="true" />
                        {cancellingJob ? "Cancelling…" : "Cancel"}
                      </button>
                    )}
                  </div>
                }
              >
                <div className="env-job-meta small muted">
                  <span>
                    Tool: <code className="mono">{activeJob.request?.tool ?? "–"}</code>
                  </span>
                  <span>
                    Location: <code className="mono">{activeJob.location}</code>
                  </span>
                  {activeJob.started && (
                    <span>
                      Elapsed:{" "}
                      <span className="mono">
                        {fmtDuration((activeJob.ended ?? Date.now() / 1000) - activeJob.started)}
                      </span>
                    </span>
                  )}
                </div>

                {/* Result banner when the job has ended */}
                {activeJob.state === "done" && (
                  <div className="notice ok">
                    <CheckCircle className="icon" aria-hidden="true" /> Environment{" "}
                    <strong>{activeJob.request?.name}</strong> created at{" "}
                    <code className="mono">{activeJob.location}</code>.
                    {activeJob.registered?.backend && (
                      <>
                        {" "}
                        Registered for backend <strong>{activeJob.registered.backend}</strong>.
                      </>
                    )}
                  </div>
                )}
                {(activeJob.state === "failed" ||
                  activeJob.state === "cancelled" ||
                  activeJob.state === "timeout") && (
                  <div className={`notice ${activeJob.state === "cancelled" ? "warn" : "error"}`}>
                    <WarningCircle className="icon" aria-hidden="true" /> Job ended with state{" "}
                    <strong>{activeJob.state}</strong>
                    {activeJob.error ? `: ${activeJob.error}` : "."}
                    {envsList.some((env) => env.managed && env.name === activeJob.request?.name) && (
                      <div className="small env-full-line">
                        What was created so far is recorded as environment <strong>{activeJob.request?.name}</strong>,
                        so the same request is refused until it is removed. The dashboard does not delete anything; in
                        a terminal: <code>tt env remove {activeJob.request?.name} --delete</code>
                      </div>
                    )}
                  </div>
                )}

                {/* Job steps with their states */}
                {activeJobSteps.length > 0 && (
                  <ol className="env-step-list">
                    {activeJobSteps.map((step, idx) => (
                      <li key={idx} className="env-step-item">
                        <div className="env-step-header">
                          <StateBadge state={step.state} />
                          <span className="chip off mono">{step.kind}</span>
                          <span>{step.label}</span>
                          {step.exit_code !== null && step.exit_code !== undefined && step.exit_code !== 0 && (
                            <span className="chip error-chip mono">exit {step.exit_code}</span>
                          )}
                        </div>
                        {step.kind === "run" ? (
                          <div className="mono small env-step-code">{formatArgv(step.argv)}</div>
                        ) : (
                          step.path && <div className="mono small muted env-step-path">{step.path}</div>
                        )}
                      </li>
                    ))}
                  </ol>
                )}

                {/* Job log */}
                <h3>
                  <TerminalTag className="icon" aria-hidden="true" /> Job output ({logLines.length} line
                  {logLines.length === 1 ? "" : "s"})
                </h3>
                <pre ref={logPreRef} onScroll={handleLogScroll} className="log env-job-log">
                  {logLines.length > 0
                    ? logLines.join("\n")
                    : isJobActive(activeJob)
                      ? "Waiting for output…"
                      : "No log output."}
                </pre>
              </Section>
            )}
          </div>
        </div>
      )}

      {/* 5. Short recent jobs list under the form */}
      {toolsData && (
        <Section title="Recent jobs">
          {jobsError && (
            <div className="notice error small">
              <WarningCircle className="icon" aria-hidden="true" /> {jobsError}
            </div>
          )}
          {recentJobs.length === 0 ? (
            <p className="muted small">No environment creation jobs in this session.</p>
          ) : (
            <div className="table-wrap">
              <table className="data">
                <thead>
                  <tr>
                    <th>State</th>
                    <th>Name</th>
                    <th>Tool</th>
                    <th>Location</th>
                    <th>When</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {recentJobs.map((job) => (
                    <tr
                      key={job.id}
                      className={activeJob?.id === job.id ? "selected" : undefined}
                    >
                      <td>
                        <StateBadge state={job.state} />
                      </td>
                      <td>
                        <strong>{job.request?.name ?? "–"}</strong>
                      </td>
                      <td className="mono small">{job.request?.tool ?? "–"}</td>
                      <td className="mono small">{job.location || "–"}</td>
                      <td className="nowrap small">{fmtTime(job.created)}</td>
                      <td>
                        <button
                          type="button"
                          onClick={() => setActiveJob(job)}
                        >
                          <Play className="icon" aria-hidden="true" />
                          {activeJob?.id === job.id ? "Showing" : "Show"}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Section>
      )}
    </main>
  );
}

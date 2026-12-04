"use client";

import { makeAssistantToolUI } from "@assistant-ui/react";
import { CheckIcon, LoaderIcon, XCircleIcon } from "lucide-react";

type ActivityArgs = {
  tool?: string;
  param?: string;
};

type ActivityResult = {
  tool?: string;
  param?: string;
  detail?: string;
  status?: string;
};

const textOf = (value: unknown) => (typeof value === "string" ? value.trim() : "");

const Field = ({ label, value }: { label: string; value: string }) => {
  if (!value) return null;
  return (
    <div className="grid gap-1">
      <div className="text-muted-foreground text-[11px] tracking-wide uppercase">{label}</div>
      <pre className="text-foreground/90 max-h-48 overflow-auto text-xs break-words whitespace-pre-wrap">
        {value}
      </pre>
    </div>
  );
};

const ActivityCard = ({
  args,
  result,
  status,
}: {
  args: ActivityArgs;
  result?: ActivityResult;
  status?: { type?: string };
}) => {
  const failed = status?.type === "incomplete" || result?.status === "error";
  const running = !failed && result == null;
  const tool = textOf(result?.tool) || textOf(args.tool) || "tool";
  const param = textOf(result?.param) || textOf(args.param);
  const detail = running ? "" : textOf(result?.detail);
  const icon = running ? (
    <LoaderIcon className="text-muted-foreground size-3.5 shrink-0 animate-spin [animation-duration:0.6s]" />
  ) : failed ? (
    <XCircleIcon className="text-destructive size-3.5 shrink-0" />
  ) : (
    <CheckIcon className="text-muted-foreground size-3.5 shrink-0" />
  );

  return (
    <details className="border-border/70 bg-muted/30 my-1 w-full max-w-xl rounded-lg border" open={running}>
      <summary className="flex cursor-pointer list-none items-center gap-2 px-2.5 py-1.5 text-sm [&::-webkit-details-marker]:hidden">
        {icon}
        <span className="min-w-0 flex-1 truncate font-medium">{tool}</span>
      </summary>
      <div className="grid gap-2 px-2.5 pb-2.5">
        <Field label="param" value={param} />
        <Field label="result" value={detail} />
      </div>
    </details>
  );
};

export const ToolActivityUI = makeAssistantToolUI<ActivityArgs, ActivityResult>({
  toolName: "tool",
  display: "standalone",
  render: ({ args, result, status }) => (
    <ActivityCard args={args} result={result} status={status} />
  ),
});

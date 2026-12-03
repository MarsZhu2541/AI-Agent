"use client";

import { Button } from "@/components/ui/button";
import { ThreadListPrimitive } from "@assistant-ui/react";
import { PlusIcon } from "lucide-react";
import { DeleteIcon } from "lucide-react";
import { CheckIcon, XIcon } from "lucide-react";
import { useState, type FC } from "react";
import { cn } from "@/lib/utils";

export type ChatSession = {
  id: string;
  title: string;
  updatedAt: string;
};

type SessionSidebarProps = {
  sessions: ChatSession[];
  sessionId: string;
  onSelect: (sessionId: string) => void;
  onNew?: () => void;
  onDelete?: (sessionId: string) => void | Promise<void>;
};

export const SessionSidebar: FC<SessionSidebarProps> = ({
                                                          sessions,
                                                          sessionId,
                                                          onSelect,
                                                          onNew,
                                                          onDelete,
                                                        }) => {
  // 当前正在确认删除的会话 id
  const [confirmingId, setConfirmingId] = useState<string | null>(null);
  // 删除进行中，防止重复点击
  const [deleting, setDeleting] = useState(false);

  const handleConfirmDelete = async (id: string) => {
    if (!onDelete || deleting) return;
    setDeleting(true);
    try {
      await onDelete(id);
      setConfirmingId(null);
    } finally {
      setDeleting(false);
    }
  };

  return (
      <ThreadListPrimitive.Root className="aui-root aui-thread-list-root bg-muted/30 flex h-full w-full min-w-0 flex-col gap-1.5 overflow-x-hidden border-r p-2">
        {onNew && (
            <Button
                variant="ghost"
                className="aui-thread-list-new hover:bg-muted flex items-center justify-start gap-1 rounded-lg px-2.5 py-2 text-start"
                onClick={onNew}
            >
              <PlusIcon />
              新对话
            </Button>
        )}

        <div className="flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto">
          {sessions.length === 0 && (
              <p className="text-muted-foreground px-2.5 py-2 text-sm">还没有对话</p>
          )}

          {sessions.map((session) => {
            const active = session.id === sessionId;
            const confirming = confirmingId === session.id;

            // 确认删除态：整行替换为「确认 / 取消」
            if (confirming) {
              return (
                  <div
                      key={session.id}
                      className="flex w-full min-w-0 items-center gap-1 rounded-lg bg-destructive/5 px-1 py-0.5"
                  >
                <span className="text-destructive min-w-0 flex-1 truncate px-2 text-sm">
                  删除“{session.title || "新对话"}”？
                </span>
                    <Button
                        type="button"
                        size="icon"
                        variant="ghost"
                        aria-label="确认删除"
                        disabled={deleting}
                        className="text-destructive hover:bg-destructive/10 size-8 shrink-0"
                        onClick={() => void handleConfirmDelete(session.id)}
                    >
                      <CheckIcon className="h-4 w-4" />
                    </Button>
                    <Button
                        type="button"
                        size="icon"
                        variant="ghost"
                        aria-label="取消删除"
                        disabled={deleting}
                        className="size-8 shrink-0"
                        onClick={() => setConfirmingId(null)}
                    >
                      <XIcon className="h-4 w-4" />
                    </Button>
                  </div>
              );
            }

            // 正常态
            return (
                <div
                    key={session.id}
                    className="group flex w-full min-w-0 items-center gap-1"
                >
                  <Button
                      variant="ghost"
                      aria-current={active ? "true" : undefined}
                      data-active={active ? "" : undefined}
                      className="aui-thread-list-item hover:bg-muted data-active:bg-muted h-auto min-w-0 flex-1 justify-start overflow-hidden rounded-lg px-3 py-2 text-start font-normal"
                      onClick={() => onSelect(session.id)}
                  >
                    <span className="min-w-0 truncate">{session.title || "新对话"}</span>
                  </Button>

                  {onDelete && (
                      <Button
                          type="button"
                          variant="ghost"
                          size="icon"
                          aria-label="删除对话"
                          className={cn(
                              "hover:bg-destructive/10 text-muted-foreground hover:text-destructive size-8 shrink-0",
                              // 移动端始终可见；md 以上 hover 或键盘聚焦时显示
                              "opacity-100 transition-opacity md:opacity-0 md:group-hover:opacity-100 md:group-focus-within:opacity-100",
                          )}
                          onClick={(e) => {
                            e.stopPropagation();
                            setConfirmingId(session.id);
                          }}
                      >
                        <DeleteIcon className="h-4 w-4" />
                      </Button>
                  )}
                </div>
            );
          })}
        </div>
      </ThreadListPrimitive.Root>
  );
};
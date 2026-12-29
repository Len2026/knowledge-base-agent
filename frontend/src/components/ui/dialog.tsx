// shadcn/ui Dialog, adapted to local theme and drawer placement.
import * as D from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import type { ComponentProps } from "react";
export const Dialog = D.Root;
export const DialogTitle = D.Title;
export const DialogDescription = D.Description;
export const DialogClose = D.Close;
export function DialogContent({
  children,
  className = "",
  ...props
}: ComponentProps<typeof D.Content>) {
  return (
    <D.Portal>
      <D.Overlay
        data-slot="dialog-overlay"
        className="fixed inset-0 z-40"
        style={{ background: "#000", opacity: 0.4 }}
      />
      <D.Content
        {...props}
        className={
          "fixed z-50 bg-card shadow-xl " +
          (className ||
            "top-1/2 left-1/2 w-[min(92vw,460px)] -translate-x-1/2 -translate-y-1/2 rounded-2xl p-6 max-h-[90dvh] overflow-auto")
        }
      >
        {children}
        <D.Close aria-label="关闭" className="absolute top-4 right-4 p-1">
          <X size={17} />
        </D.Close>
      </D.Content>
    </D.Portal>
  );
}

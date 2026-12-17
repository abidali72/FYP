import mark from "./brand-mark.svg";
import { cn } from "../utils/cn";

export interface BrandMarkProps {
  className?: string;
  size?: number;
}

export function BrandMark({ className, size = 34 }: BrandMarkProps) {
  return (
    <img
      src={mark}
      alt=""
      width={size}
      height={size}
      className={cn("shrink-0", className)}
    />
  );
}

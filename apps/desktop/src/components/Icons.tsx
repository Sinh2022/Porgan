import React from "react";

interface IconProps {
  size?: number;
  className?: string;
}

export const FolderIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <path
      d="M2.5 5.25C2.5 4.28 3.28 3.5 4.25 3.5H7.73C8.24 3.5 8.73 3.72 9.07 4.11L10.18 5.38C10.37 5.6 10.65 5.72 10.94 5.72H15.75C16.72 5.72 17.5 6.5 17.5 7.47V14.75C17.5 15.72 16.72 16.5 15.75 16.5H4.25C3.28 16.5 2.5 15.72 2.5 14.75V5.25Z"
      stroke="currentColor"
      strokeWidth="1.4"
    />
  </svg>
);

export const MusicNoteIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <path
      d="M8.5 14.5V4.8L16 3.5V12.5M8.5 14.5C8.5 15.88 7.38 17 6 17C4.62 17 3.5 15.88 3.5 14.5C3.5 13.12 4.62 12 6 12C7.38 12 8.5 13.12 8.5 14.5ZM16 12.5C16 13.88 14.88 15 13.5 15C12.12 15 11 13.88 11 12.5C11 11.12 12.12 10 13.5 10C14.88 10 16 11.12 16 12.5Z"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const LayersIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <path
      d="M10 3L17 6.75L10 10.5L3 6.75L10 3Z"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinejoin="round"
    />
    <path
      d="M3 10.25L10 14L17 10.25M3 13.5L10 17.25L17 13.5"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const ClockIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <circle cx="10" cy="10" r="7.25" stroke="currentColor" strokeWidth="1.4" />
    <path d="M10 5.75V10.25L13 12" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
  </svg>
);

export const SettingsIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <circle cx="10" cy="10" r="2.75" stroke="currentColor" strokeWidth="1.4" />
    <path
      d="M10 2.75V4.25M10 15.75V17.25M4.87 4.87L5.93 5.93M14.07 14.07L15.13 15.13M2.75 10H4.25M15.75 10H17.25M4.87 15.13L5.93 14.07M14.07 5.93L15.13 4.87"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinecap="round"
    />
  </svg>
);

export const PlayIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" className={className}>
    <path d="M4.25 2.78C3.78 2.5 3.2 2.84 3.2 3.38V12.62C3.2 13.16 3.78 13.5 4.25 13.22L12.15 8.6C12.62 8.33 12.62 7.67 12.15 7.4L4.25 2.78Z" />
  </svg>
);

export const SearchIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <circle cx="7" cy="7" r="4.75" stroke="currentColor" strokeWidth="1.4" />
    <path d="M10.5 10.5L13.75 13.75" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
  </svg>
);

export const TerminalIcon: React.FC<IconProps> = ({ size = 15, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <rect x="1.75" y="2.75" width="12.5" height="10.5" rx="2" stroke="currentColor" strokeWidth="1.3" />
    <path d="M4.5 6L6.75 8L4.5 10M8 10H11.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const ExternalIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M9.5 2.5H13.5V6.5M13.5 2.5L7.5 8.5M6.5 3.5H4C3.17 3.5 2.5 4.17 2.5 5V12C2.5 12.83 3.17 13.5 4 13.5H11C11.83 13.5 12.5 12.83 12.5 12V9.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const ChevronIcon: React.FC<IconProps & { rotated?: boolean }> = ({ size = 14, rotated, className }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 16 16"
    fill="none"
    className={className}
    style={{ transform: rotated ? "rotate(180deg)" : "rotate(0deg)", transition: "transform 160ms ease" }}
  >
    <path d="M4 6L8 10L12 6" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const ResetIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M3 8A5 5 0 1 1 4.46 11.54M3 4.5V8H6.5" stroke="currentColor" strokeWidth="1.3" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const BackIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M13 8H3.5M7 4L3 8L7 12" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const RefreshIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M13 8A5 5 0 1 1 11.54 4.46M13 2.5V6H9.5" stroke="currentColor" strokeWidth="1.35" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

export const PlusIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M8 3V13M3 8H13" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
  </svg>
);

export const ClearIcon: React.FC<IconProps> = ({ size = 12, className }) => (
  <svg width={size} height={size} viewBox="0 0 12 12" fill="none" className={className}>
    <path d="M2.5 2.5L9.5 9.5M9.5 2.5L2.5 9.5" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
  </svg>
);

export const FolderOpenIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M2 4.5C2 3.67 2.67 3 3.5 3H6.2L7.6 4.5H12.5C13.33 4.5 14 5.17 14 6V6.75H4.2L2.3 12.2C2.11 12.02 2 11.77 2 11.5V4.5Z" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
    <path d="M3.6 7.5H14L12.5 12.5C12.35 12.81 12.04 13 11.7 13H2.6C2.25 13 2 12.66 2.12 12.33L3.6 7.5Z" stroke="currentColor" strokeWidth="1.3" strokeLinejoin="round" />
  </svg>
);

export const GripIcon: React.FC<IconProps> = ({ size = 12, className }) => (
  <svg width={size} height={size} viewBox="0 0 12 12" fill="currentColor" className={className}>
    <circle cx="4" cy="2.5" r="1" />
    <circle cx="8" cy="2.5" r="1" />
    <circle cx="4" cy="6" r="1" />
    <circle cx="8" cy="6" r="1" />
    <circle cx="4" cy="9.5" r="1" />
    <circle cx="8" cy="9.5" r="1" />
  </svg>
);

export const MenuIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <path d="M3 5H17M3 10H17M3 15H17" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
  </svg>
);

export const SlidersIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path d="M2 4H14M2 8H14M2 12H14" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    <circle cx="5.5" cy="4" r="1.4" fill="currentColor" />
    <circle cx="10.5" cy="8" r="1.4" fill="currentColor" />
    <circle cx="6.5" cy="12" r="1.4" fill="currentColor" />
  </svg>
);

export const EditIcon: React.FC<IconProps> = ({ size = 12, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path
      d="M11.5 2.5L13.5 4.5L5.5 12.5H3.5V10.5L11.5 2.5Z"
      stroke="currentColor"
      strokeWidth="1.35"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const TrashIcon: React.FC<IconProps> = ({ size = 12, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path
      d="M3 4.5H13M6 4.5V3H10V4.5M5 4.5L5.5 13H10.5L11 4.5"
      stroke="currentColor"
      strokeWidth="1.3"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

export const MeterIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path
      d="M2.5 10.5V5.5M5.2 12.5V3.5M8 11V5M10.8 13V3M13.5 10V6"
      stroke="currentColor"
      strokeWidth="1.45"
      strokeLinecap="round"
    />
  </svg>
);

export const QueueIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <path
      d="M3.5 5.5H13.5M3.5 10H11.5M3.5 14.5H9.5"
      stroke="currentColor"
      strokeWidth="1.4"
      strokeLinecap="round"
    />
    <path
      d="M13.5 11.2L17 13.5L13.5 15.8V11.2Z"
      fill="currentColor"
    />
  </svg>
);

export const TemplateIcon: React.FC<IconProps> = ({ size = 16, className }) => (
  <svg width={size} height={size} viewBox="0 0 20 20" fill="none" className={className}>
    <rect x="3" y="3.5" width="6" height="5.5" rx="1.2" stroke="currentColor" strokeWidth="1.35" />
    <rect x="11" y="3.5" width="6" height="5.5" rx="1.2" stroke="currentColor" strokeWidth="1.35" />
    <rect x="3" y="11" width="6" height="5.5" rx="1.2" stroke="currentColor" strokeWidth="1.35" />
    <rect x="11" y="11" width="6" height="5.5" rx="1.2" stroke="currentColor" strokeWidth="1.35" />
  </svg>
);

export const EyeIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path
      d="M1.5 8C2.9 5.2 5.25 3.75 8 3.75C10.75 3.75 13.1 5.2 14.5 8C13.1 10.8 10.75 12.25 8 12.25C5.25 12.25 2.9 10.8 1.5 8Z"
      stroke="currentColor"
      strokeWidth="1.3"
      strokeLinejoin="round"
    />
    <circle cx="8" cy="8" r="2" stroke="currentColor" strokeWidth="1.3" />
  </svg>
);

export const SparklesIcon: React.FC<IconProps> = ({ size = 15, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path
      d="M8 2L9.2 5.6L12.8 6.8L9.2 8L8 11.6L6.8 8L3.2 6.8L6.8 5.6L8 2Z"
      stroke="currentColor"
      strokeWidth="1.25"
      strokeLinejoin="round"
    />
    <path d="M12.5 11V14M11 12.5H14" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" />
  </svg>
);

export const StarIcon: React.FC<IconProps> = ({ size = 14, className }) => (
  <svg width={size} height={size} viewBox="0 0 16 16" fill="none" className={className}>
    <path
      d="M8 1.5l1.95 3.95 4.35.63-3.15 3.07.74 4.34L8 11.44l-3.89 2.05.74-4.34L1.7 6.08l4.35-.63L8 1.5z"
      stroke="currentColor"
      strokeWidth="1.3"
      strokeLinejoin="round"
    />
  </svg>
);

export const WinMinIcon: React.FC = () => (
  <svg width="10" height="10" viewBox="0 0 10 10"><path d="M1 5H9" stroke="currentColor" strokeWidth="1" /></svg>
);

export const WinMaxIcon: React.FC<{ maximized?: boolean }> = ({ maximized }) =>
  maximized ? (
    <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
      <rect x="1.5" y="3" width="5.5" height="5.5" stroke="currentColor" strokeWidth="1" />
      <path d="M3.5 3V1.5H8.5V6.5H7" stroke="currentColor" strokeWidth="1" />
    </svg>
  ) : (
    <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
      <rect x="1.5" y="1.5" width="7" height="7" stroke="currentColor" strokeWidth="1" />
    </svg>
  );

export const WinCloseIcon: React.FC = () => (
  <svg width="10" height="10" viewBox="0 0 10 10">
    <path d="M1.5 1.5L8.5 8.5M8.5 1.5L1.5 8.5" stroke="currentColor" strokeWidth="1.1" />
  </svg>
);

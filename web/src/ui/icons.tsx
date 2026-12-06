/** Line icons drawn for Echo, always shown beside a word. */
import type { JSX } from "preact";

type P = { size?: number };

const base = (size: number, children: JSX.Element | JSX.Element[]) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    stroke-width="2.2"
    stroke-linecap="round"
    stroke-linejoin="round"
    aria-hidden="true"
    focusable="false"
  >
    {children}
  </svg>
);

export const Speaker = ({ size = 24 }: P) =>
  base(size, [
    <path key="a" d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z" />,
    <path key="b" d="M15.5 9a4 4 0 0 1 0 6" />,
    <path key="c" d="M18 6.5a7.5 7.5 0 0 1 0 11" />,
  ]);

export const Check = ({ size = 24 }: P) => base(size, <path d="M4.5 12.5l5 5 10-11" />);

export const Cross = ({ size = 24 }: P) => base(size, [<path key="a" d="M6 6l12 12" />, <path key="b" d="M18 6L6 18" />]);

export const Play = ({ size = 24 }: P) => base(size, <path d="M7 4.8v14.4L19 12z" fill="currentColor" stroke="none" />);

export const Pause = ({ size = 24 }: P) =>
  base(size, [<path key="a" d="M8 5v14" />, <path key="b" d="M16 5v14" />]);

export const Stop = ({ size = 24 }: P) => base(size, <rect x="6" y="6" width="12" height="12" rx="2" />);

export const Mic = ({ size = 24 }: P) =>
  base(size, [
    <rect key="a" x="9" y="3" width="6" height="11" rx="3" />,
    <path key="b" d="M5.5 11a6.5 6.5 0 0 0 13 0" />,
    <path key="c" d="M12 17.5V21" />,
  ]);

export const Gear = ({ size = 24 }: P) =>
  base(size, [
    <circle key="a" cx="12" cy="12" r="3" />,
    <path
      key="b"
      d="M19.4 15a1.7 1.7 0 0 0 .3 1.8l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.8-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.8.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.8 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.8l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.8.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.8-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.8V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"
    />,
  ]);

export const Back = ({ size = 24 }: P) => base(size, <path d="M15 5l-7 7 7 7" />);

export const Again = ({ size = 24 }: P) =>
  base(size, [<path key="a" d="M4 12a8 8 0 1 0 2.4-5.7" />, <path key="b" d="M4 4v5h5" />]);

export const Keyboard = ({ size = 24 }: P) =>
  base(size, [
    <rect key="a" x="2.5" y="6" width="19" height="12" rx="2.5" />,
    <path key="b" d="M6.5 10h.01M10 10h.01M14 10h.01M17.5 10h.01M8 14h8" />,
  ]);

export const Search = ({ size = 24 }: P) =>
  base(size, [<circle key="a" cx="11" cy="11" r="6.5" />, <path key="b" d="M16 16l4.5 4.5" />]);

export const Trash = ({ size = 24 }: P) =>
  base(size, [
    <path key="a" d="M4.5 7h15" />,
    <path key="b" d="M9.5 7V4.5h5V7" />,
    <path key="c" d="M6.5 7l1 13h9l1-13" />,
  ]);

export const Book = ({ size = 24 }: P) =>
  base(size, [
    <path key="a" d="M4.5 5.5A2 2 0 0 1 6.5 3.5H19v15H6.5a2 2 0 0 0-2 2z" />,
    <path key="b" d="M4.5 20.5V5.5" />,
    <path key="c" d="M9 8h6" />,
  ]);

export const Clock = ({ size = 24 }: P) =>
  base(size, [<circle key="a" cx="12" cy="12" r="8.5" />, <path key="b" d="M12 7.5V12l3 2" />]);

export const Info = ({ size = 24 }: P) =>
  base(size, [<circle key="a" cx="12" cy="12" r="8.5" />, <path key="b" d="M12 11v5.5" />, <path key="c" d="M12 7.6v.01" />]);

export const Plus = ({ size = 24 }: P) => base(size, [<path key="a" d="M12 5v14" />, <path key="b" d="M5 12h14" />]);

export const Download = ({ size = 24 }: P) =>
  base(size, [<path key="a" d="M12 4v11" />, <path key="b" d="M7.5 10.5L12 15l4.5-4.5" />, <path key="c" d="M5 19.5h14" />]);

export const Printer = ({ size = 24 }: P) =>
  base(size, [
    <path key="a" d="M7 9V3.5h10V9" />,
    <rect key="b" x="3.5" y="9" width="17" height="7.5" rx="2" />,
    <path key="c" d="M7 14h10v6.5H7z" />,
  ]);

export const Chat = ({ size = 24 }: P) =>
  base(size, [<path key="a" d="M4.5 5.5h15v10h-8l-4.5 4v-4h-2.5z" />, <path key="b" d="M8.5 9.5h7M8.5 12.5h4.5" />]);

export const IdCard = ({ size = 24 }: P) =>
  base(size, [
    <rect key="a" x="3" y="5" width="18" height="14" rx="2.5" />,
    <circle key="b" cx="8.5" cy="11" r="2" />,
    <path key="c" d="M5.8 16c.6-1.4 1.6-2 2.7-2s2.1.6 2.7 2M14 10h4M14 13.5h4" />,
  ]);

export const Pencil = ({ size = 24 }: P) =>
  base(size, [<path key="a" d="M4 20l1-4.5L15.5 5l3.5 3.5L8.5 19z" />, <path key="b" d="M13.5 7l3.5 3.5" />]);

export const Upload = ({ size = 24 }: P) =>
  base(size, [<path key="a" d="M12 16V5" />, <path key="b" d="M7.5 9.5L12 5l4.5 4.5" />, <path key="c" d="M5 19.5h14" />]);

export const Eye = ({ size = 24 }: P) =>
  base(size, [
    <path key="a" d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z" />,
    <circle key="b" cx="12" cy="12" r="3" />,
  ]);

export const Undo = ({ size = 24 }: P) =>
  base(size, [<path key="a" d="M9 7L4.5 11.5 9 16" />, <path key="b" d="M4.5 11.5H15a4.5 4.5 0 0 1 0 9h-3" />]);

export const Turn = ({ size = 24 }: P) =>
  base(size, [
    <path key="a" d="M4 9a8 8 0 0 1 14.5-3.5" />,
    <path key="b" d="M19 3v4h-4" />,
    <path key="c" d="M20 15a8 8 0 0 1-14.5 3.5" />,
    <path key="d" d="M5 21v-4h4" />,
  ]);

export const Lock = ({ size = 24 }: P) =>
  base(size, [<rect key="a" x="5" y="10.5" width="14" height="10" rx="2" />, <path key="b" d="M8 10.5V7.5a4 4 0 0 1 8 0v3" />]);

export const Unlock = ({ size = 24 }: P) =>
  base(size, [<rect key="a" x="5" y="10.5" width="14" height="10" rx="2" />, <path key="b" d="M8 10.5V7.5a4 4 0 0 1 7.6-1.7" />]);

export const Earlier = ({ size = 24 }: P) => base(size, <path d="M6 15l6-6 6 6" />);

export const Later = ({ size = 24 }: P) => base(size, <path d="M6 9l6 6 6-6" />);

export const Camera = ({ size = 24 }: P) =>
  base(size, [
    <path key="a" d="M4 8.5h3l1.5-2.5h7L17 8.5h3v10.5H4z" />,
    <circle key="b" cx="12" cy="13.5" r="3.5" />,
  ]);

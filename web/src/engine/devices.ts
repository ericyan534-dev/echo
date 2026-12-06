/** The microphone list in plain words: this device's own first, then any
 * others by name. Browser aliases ("default", "communications") are not
 * separate microphones and are left out. */
export interface MicChoice {
  id: string;
  label: string;
}

type Device = Pick<MediaDeviceInfo, "deviceId" | "label"> & { groupId?: string };

export function micChoices(devices: Device[]): { choices: MicChoice[]; namesHidden: boolean } {
  // The microphone the "default" alias points at is this device's own: it is
  // already the first choice, so it is not listed twice.
  const builtIn = devices.find((d) => d.deviceId === "default")?.groupId;
  const real = devices.filter(
    (d) =>
      d.deviceId &&
      d.deviceId !== "default" &&
      d.deviceId !== "communications" &&
      !(builtIn && d.groupId === builtIn),
  );
  const namesHidden = devices.length === 0 || devices.some((d) => !d.label);
  const choices: MicChoice[] = [{ id: "", label: "This device’s microphone" }];
  real.forEach((d, i) => choices.push({ id: d.deviceId, label: d.label || `Another microphone ${i + 1}` }));
  return { choices, namesHidden };
}

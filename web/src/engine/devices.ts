/** The microphone list in plain words: this device's own first, then any
 * others by name. Browser aliases ("default", "communications") are not
 * separate microphones and are left out. */
export interface MicChoice {
  id: string;
  label: string;
}

export function micChoices(devices: Pick<MediaDeviceInfo, "deviceId" | "label">[]): { choices: MicChoice[]; namesHidden: boolean } {
  const real = devices.filter((d) => d.deviceId && d.deviceId !== "default" && d.deviceId !== "communications");
  const namesHidden = devices.length === 0 || devices.some((d) => !d.label);
  const choices: MicChoice[] = [{ id: "", label: "This device’s microphone" }];
  real.forEach((d, i) => choices.push({ id: d.deviceId, label: d.label || `Another microphone ${i + 1}` }));
  return { choices, namesHidden };
}

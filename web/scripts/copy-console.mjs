// The engineering console ships beside the app at /console.
import { cpSync } from "node:fs";
cpSync(new URL("../../console/", import.meta.url), new URL("../dist/console/", import.meta.url), { recursive: true });

// Keep clean installs reproducible. Refresh a missing or out-of-date root lock once.
const { existsSync } = require("node:fs");
const { spawnSync } = require("node:child_process");
const { isDeepStrictEqual } = require("node:util");
const pkg = require("../package.json");
const locked = existsSync("package-lock.json") && require("../package-lock.json").packages?.[""];
const current = locked && ["dependencies", "optionalDependencies"].every(
  key => isDeepStrictEqual(pkg[key], locked[key])
);
const npm = process.platform === "win32" ? (process.argv[2] === "npm.exe" ? "npm.exe" : "npm.cmd") : "npm";
const result = spawnSync(npm, [current ? "ci" : "install"], {
  stdio: "inherit", shell: npm === "npm.cmd"
});
if (result.error) throw result.error;
process.exitCode = result.status ?? 1;

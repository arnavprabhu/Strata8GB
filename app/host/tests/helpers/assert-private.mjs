import assert from 'node:assert/strict';
import { statSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { dirname, join } from 'node:path';
import { currentUserSid } from '../../server/private-file.mjs';

/** The effective protection of a file: mode 0600 on POSIX, the exact DACL (one protected entry for this user, or inherited from a protected owner-only parent folder) on NTFS.
 *  The DACL is read through .NET (File.GetAccessControl), not Get-Acl: Get-Acl lives in a module Windows PowerShell has to load, and a
 *  Windows PowerShell started under PowerShell 7 (GitHub's Windows runners) failed to load it ("the module could not be loaded").
 *  The entries are compared by SID, not as SDDL text: SDDL writes some accounts as an alias (the built-in Administrator, which GitHub's
 *  runners run as, is "LA", not its S-1-5-21-...-500). */
export function assertPrivate(path) {
  if (process.platform !== 'win32') { assert.equal(statSync(path).mode & 0o777, 0o600); return; }
  const escapedPath = path.replace(/'/g, "''");
  const escapedParent = dirname(path).replace(/'/g, "''");
  const script = `$a = [System.IO.File]::GetAccessControl('${escapedPath}'); 'protected=' + $a.AreAccessRulesProtected; `
    + `$a.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) | ForEach-Object { 'file=' + $_.IdentityReference.Value + '|' + $_.FileSystemRights + '|' + $_.AccessControlType + '|inherited=' + $_.IsInherited }; `
    + `$p = [System.IO.Directory]::GetAccessControl('${escapedParent}'); 'parentProtected=' + $p.AreAccessRulesProtected; `
    + `$p.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]) | ForEach-Object { 'parent=' + $_.IdentityReference.Value + '|' + $_.FileSystemRights + '|' + $_.AccessControlType + '|inherited=' + $_.IsInherited }; `
    + `'sddl=' + $a.GetSecurityDescriptorSddlForm('Access')`;
  const lines = execFileSync(join(process.env.SystemRoot, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe'), ['-NoProfile', '-NonInteractive', '-Command', script],
    { encoding: 'utf8', timeout: 30000, windowsHide: true }).split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  const sddl = lines.find(line => line.startsWith('sddl=')) ?? '';
  const sid = currentUserSid();
  const fileProtected = lines.includes('protected=True');
  const fileRules = lines.filter(line => line.startsWith('file=')).map(line => line.slice(5));
  const parentProtected = lines.includes('parentProtected=True');
  const parentRules = lines.filter(line => line.startsWith('parent=')).map(line => line.slice(7));
  const explicitOwnerOnly = fileProtected
    && fileRules.length === 1
    && fileRules[0] === `${sid}|FullControl|Allow|inherited=False`;
  const inheritedOwnerOnly = parentProtected
    && fileRules.length === 1
    && fileRules[0] === `${sid}|FullControl|Allow|inherited=True`
    && parentRules.length === 1
    && parentRules[0] === `${sid}|FullControl|Allow|inherited=False`;
  assert.ok(explicitOwnerOnly || inheritedOwnerOnly, `ACL is not owner-only: ${sddl}`);
}

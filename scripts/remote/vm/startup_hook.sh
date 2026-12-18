#!/bin/bash
# The instance's startup-script metadata. The real script is installed by vm.sh setup.

# The guest agent installs SSH keys. A hard stop can leave one of its plugin state files empty, and then it fails at
# every boot ("unable to decode plugin state file ... EOF"; seen with Ubuntu 26.04's agent 20260819), which locks SSH
# out. The startup script runner doesn't depend on it, so repair it here: drop empty state files and restart it.
if systemctl is-failed --quiet google-guest-agent-manager.service; then
  echo "mastermind: guest agent failed; removing empty plugin state files and restarting it"
  find /var/lib/google-guest-agent* -name '*.gob' -size 0 -print -delete 2> /dev/null
  systemctl reset-failed google-guest-agent-manager.service
  systemctl restart google-guest-agent-manager.service
  systemctl is-active google-guest-agent-manager.service
fi

# The agent also writes the sudo rule for gcloud's users, on its first boot. If that boot was cut short, write it here.
if getent group google-sudoers > /dev/null && [ ! -s /etc/sudoers.d/google_sudoers ]; then
  echo "mastermind: no sudo rule for google-sudoers; sudoers.d has: $(ls /etc/sudoers.d | tr '\n' ' ')"
  echo '%google-sudoers ALL=(ALL:ALL) NOPASSWD:ALL' > /etc/sudoers.d/google_sudoers
  chmod 440 /etc/sudoers.d/google_sudoers
fi

if [ -x /opt/mastermind/startup.sh ]; then
  exec /opt/mastermind/startup.sh
fi

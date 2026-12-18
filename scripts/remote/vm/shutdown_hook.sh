#!/bin/bash
# The instance's shutdown-script metadata. The real script is installed by vm.sh setup.
if [ -x /opt/mastermind/shutdown.sh ]; then
  exec /opt/mastermind/shutdown.sh
fi

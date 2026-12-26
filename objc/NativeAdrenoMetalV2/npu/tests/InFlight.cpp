// SPDX-License-Identifier: BSD-2-Clause-Patent
// Wait for the test daemon's bootstrap counters to prove RUN is in flight.
// The harness owns and terminates the daemon, never a PID supplied by a client.
#include "../opd_npu_client.cpp"
#include "daemon/Counters.h"
#include <unistd.h>

int main() {
    mach_port_t port;
    if (bootstrap_look_up(bootstrap_port,serviceName(),&port)) return 2;
    uint64_t until = now()+10*NSEC_PER_SEC;
    while (now() < until) {
        Request request{};
        Response reply{};
        if (exchange(port,Info,request,sizeof request,reply,until)) return 2;
        npud::Counters c;
        memcpy(&c,&reply.info,sizeof c);
        if (c.started > c.finished) return 0;
        usleep(10000);
    }
    return 1;
}

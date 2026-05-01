include ../makefile_defs.mk

TARGETS := two_usm_ptr_probe nbody_like_probe

all: $(TARGETS)

two_usm_ptr_probe: two_usm_ptr_probe.cpp
	$(UNISYCL) $(CXXFLAGS) $(LDFLAGS) $(UNISYCL_LDFLAGS) \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 -o $@ $<

nbody_like_probe: nbody_like_probe.cpp
	$(UNISYCL) $(CXXFLAGS) $(LDFLAGS) $(UNISYCL_LDFLAGS) \
	-I$(UNISYCL_INSTALL_ROOT)/include -O3 -o $@ $<

clean:
	rm -f $(TARGETS) *.ron *.cu *.c

run: two_usm_ptr_probe
	CHARM_SYCL_RTS=$${CHARM_SYCL_RTS:-cuda} IRIS_ARCHS=$${IRIS_ARCHS:-cuda} ./two_usm_ptr_probe $${N:-4096}

run-nbody-like: nbody_like_probe
	CHARM_SYCL_RTS=$${CHARM_SYCL_RTS:-cuda} IRIS_ARCHS=$${IRIS_ARCHS:-cuda} ./nbody_like_probe $${N:-4096}

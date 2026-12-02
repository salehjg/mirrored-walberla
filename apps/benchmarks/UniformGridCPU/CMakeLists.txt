waLBerla_link_files_to_builddir( "*.prm" )
waLBerla_link_files_to_builddir( "*.py" )
waLBerla_link_files_to_builddir( "simulation_setup" )


foreach(streaming_pattern pull push aa esotwist esopull esopush)
    foreach(stencil d3q19 d3q27)
        foreach (collision_setup srt trt mrt mrt-overrelax central central-overrelax cumulant cumulant-overrelax cumulant-K17 entropic smagorinsky qr)
            # KBC methods only for D2Q9 and D3Q27 defined
            if (${collision_setup} STREQUAL "entropic" AND ${stencil} STREQUAL "d3q19")
                continue()
            endif (${collision_setup} STREQUAL "entropic" AND ${stencil} STREQUAL "d3q19")
            if (${collision_setup} STREQUAL "cumulant-K17" AND ${stencil} STREQUAL "d3q19")
                continue()
            endif (${collision_setup} STREQUAL "cumulant-K17" AND ${stencil} STREQUAL "d3q19")

            set(config ${stencil}_${streaming_pattern}_${collision_setup})
            waLBerla_generate_target_from_python(NAME UniformGridCPUGenerated_${config}
                    FILE UniformGridCPU.py
                    CODEGEN_CFG ${config}
                    OUT_FILES UniformGridCPUStorageSpecification.h UniformGridCPUStorageSpecification.cpp
                    UniformGridCPUSweepCollection.h UniformGridCPUSweepCollection.cpp
                    NoSlip.cpp NoSlip.h
                    UBB.cpp UBB.h
                    UniformGridCPUBoundaryCollection.h
                    UniformGridCPU_StreamOnlyKernel.cpp UniformGridCPU_StreamOnlyKernel.h
                    UniformGridCPU_InfoHeader.h
                    )

            add_executable ( UniformGridCPU_${config} UniformGridCPU.cpp )
            target_link_libraries ( UniformGridCPU_${config} walberla::blockforest walberla::boundary
                    walberla::core walberla::domain_decomposition walberla::field walberla::geometry
                    walberla::python_coupling walberla::timeloop walberla::vtk UniformGridCPUGenerated_${config} )

            # all configs are excluded from all except for pull d3q27.
            if (${streaming_pattern} STREQUAL "pull" AND ${stencil} STREQUAL "d3q27")
                set_target_properties( UniformGridCPUGenerated_${config} PROPERTIES EXCLUDE_FROM_ALL FALSE)
                set_target_properties( UniformGridCPU_${config} PROPERTIES EXCLUDE_FROM_ALL FALSE)
            else()
                set_target_properties( UniformGridCPUGenerated_${config} PROPERTIES EXCLUDE_FROM_ALL TRUE)
                set_target_properties( UniformGridCPU_${config} PROPERTIES EXCLUDE_FROM_ALL TRUE)
            endif(${streaming_pattern} STREQUAL "pull" AND ${stencil} STREQUAL "d3q27")

        endforeach ()
    endforeach()
endforeach()

# Additional configs with a fourth part, the vector instruction set of the LBM kernels (see UniformGridCPU.py),
# e.g. -DUNIFORMGRIDCPU_EXTRA_CONFIGS="d3q19_aa_srt_rvv.lgcy;d3q19_aa_srt_rvv.our1-vf-fma"; a suffix "+zvl" compiles
# the generated code with -mrvv-vector-bits=zvl too, as rvv.our2's always is
set( UNIFORMGRIDCPU_EXTRA_CONFIGS "" CACHE STRING "Additional UniformGridCPU configs <stencil>_<pattern>_<collision>_<instruction set>" )
foreach( config ${UNIFORMGRIDCPU_EXTRA_CONFIGS} )
    waLBerla_generate_target_from_python(NAME UniformGridCPUGenerated_${config}
            FILE UniformGridCPU.py
            CODEGEN_CFG ${config}
            OUT_FILES UniformGridCPUStorageSpecification.h UniformGridCPUStorageSpecification.cpp
            UniformGridCPUSweepCollection.h UniformGridCPUSweepCollection.cpp
            NoSlip.cpp NoSlip.h
            UBB.cpp UBB.h
            UniformGridCPUBoundaryCollection.h
            UniformGridCPU_StreamOnlyKernel.cpp UniformGridCPU_StreamOnlyKernel.h
            UniformGridCPU_InfoHeader.h
            )
    if( config MATCHES "_rvv[.]our2-|[+]zvl$" )
        # rvv.our2's fixed-size vector types (pystencils' rvv_our2.h) need it; only the generated code gets it
        target_compile_options( UniformGridCPUGenerated_${config} PRIVATE -mrvv-vector-bits=zvl )
    endif()
    # a config's own flags for its generated code, e.g. the -D macros of pystencils' rvv_our2_tune.h
    # (walberla-rvv-support, docs/notes16: bench.py passes WALBERLA_KERNEL_FLAGS_<config>, a ;-list)
    if( DEFINED WALBERLA_KERNEL_FLAGS_${config} )
        target_compile_options( UniformGridCPUGenerated_${config} PRIVATE ${WALBERLA_KERNEL_FLAGS_${config}} )
    endif()

    add_executable ( UniformGridCPU_${config} UniformGridCPU.cpp )
    target_link_libraries ( UniformGridCPU_${config} walberla::blockforest walberla::boundary
            walberla::core walberla::domain_decomposition walberla::field walberla::geometry
            walberla::python_coupling walberla::timeloop walberla::vtk UniformGridCPUGenerated_${config} )
endforeach()

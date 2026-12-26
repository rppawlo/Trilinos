// @HEADER
// *****************************************************************************
//        Phalanx: A Partial Differential Equation Field Evaluation
//       Kernel for Flexible Management of Complex Dependency Chains
//
// Copyright 2008 NTESS and the Phalanx contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef PHALANX_KOKKOS_VIEW_FACTORY_HPP
#define PHALANX_KOKKOS_VIEW_FACTORY_HPP

#include "Phalanx_config.hpp"
#include "Phalanx_KokkosDeviceTypes.hpp"
#include "Phalanx_FieldTag.hpp"
#include "Phalanx_DataLayout.hpp"
#include "Phalanx_TypeList.hpp"
#include "Sacado.hpp"
#include <any>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

namespace PHX {

  namespace view_factory_detail {

    //! Appends N pointers to T: add_pointers_t<double,3> is double***.
    template<typename T, std::size_t N>
    struct add_pointers { using type = typename add_pointers<T*,N-1>::type; };

    template<typename T>
    struct add_pointers<T,0> { using type = T; };

    template<typename T, std::size_t N>
    using add_pointers_t = typename add_pointers<T,N>::type;

    //! True for scalar types whose Kokkos::View needs a trailing runtime derivative dimension.
    template<typename T> inline constexpr bool needs_derivative_dimension = false;

    template<typename T>
    inline constexpr bool needs_derivative_dimension<Sacado::Fad::DFad<T>> = true;

    template<typename T>
    inline constexpr bool needs_derivative_dimension<Sacado::ELRCacheFad::DFad<T>> = true;

    template<typename T, int N>
    inline constexpr bool needs_derivative_dimension<Sacado::Fad::SLFad<T,N>> = true;

    //! Compile time limit on the number of derivatives; zero means no limit.
    template<typename T> inline constexpr int max_derivative_dimension = 0;

    template<typename T, int N>
    inline constexpr int max_derivative_dimension<Sacado::Fad::SLFad<T,N>> = N;

    /** \brief Allocates a View of rank sizeof...(I) using the field's dimensions,
        followed by any extra (hidden) dimensions. */
    template<typename ScalarT, typename Layout, typename Device,
             std::size_t... I, typename... Extra>
    Kokkos::View<add_pointers_t<ScalarT,sizeof...(I)>,Layout,Device>
    makeView(const PHX::FieldTag& t, std::index_sequence<I...>, Extra... extra)
    {
      const PHX::DataLayout& dl = t.dataLayout();
      return Kokkos::View<add_pointers_t<ScalarT,sizeof...(I)>,Layout,Device>(t.identifier(),
                                                                             dl.dimension(I)...,
                                                                             extra...);
    }

    /** \brief Allocates a View whose rank matches the field's runtime rank (1 to 7).
        Returns an empty std::any for any other rank. */
    template<typename ScalarT, typename Layout, typename Device, typename... Extra>
    std::any makeViewOfFieldRank(const PHX::FieldTag& t, Extra... extra)
    {
      std::any a;
      const auto rank = t.dataLayout().rank();
      PHX::mpl::for_each_index<7>([&]<std::size_t R>() {
        if (rank == R+1)
          a = makeView<ScalarT,Layout,Device>(t,std::make_index_sequence<R+1>{},extra...);
      });
      return a;
    }

  }

  template<typename ScalarT, typename Layout, typename Device>
  class KokkosViewFactory {
  public:
    /** \brief Allocates the Kokkos::View for a field and returns it in a std::any.

        Supports field ranks 1 through 7. Sacado DFad, ELRCacheFad::DFad and
        SLFad scalar types need the number of derivatives in
        extended_dimensions; it adds a hidden trailing dimension to the View.
    */
    static std::any buildView(const PHX::FieldTag& t,
                              const std::vector<PHX::index_size_type>& extended_dimensions = std::vector<PHX::index_size_type>(0));
  };

  template<typename ScalarT, typename Layout, typename Device>
  std::any
  KokkosViewFactory<ScalarT,Layout,Device>::buildView(const PHX::FieldTag& t,
                                                      [[maybe_unused]] const std::vector<PHX::index_size_type>& extended_dimensions)
  {
    using namespace view_factory_detail;

    if constexpr (needs_derivative_dimension<ScalarT>) {
      TEUCHOS_TEST_FOR_EXCEPTION(extended_dimensions.size() != 1,std::runtime_error,
                                 "Error in PHX::KokkosViewFactory::buildView() the Sacado Fad type requires a runtime specified array dimension size of the number of derivitives.  Please set this using the function \"setKokkosExtendedDataTypeDimensions()\" on the field manager!");

      if constexpr (max_derivative_dimension<ScalarT> > 0) {
        TEUCHOS_TEST_FOR_EXCEPTION((extended_dimensions[0] > max_derivative_dimension<ScalarT>), std::logic_error,
                                   "Error: The MDField \"" << t.identifier()
                                   << "\" has an SLFAD compile time derivative size limit of "
                                   << max_derivative_dimension<ScalarT> << ", but the runtime requested derivative size "
                                   << extended_dimensions[0] << ", is larger.");
      }

      // The Fad type contains a hidden dimension of the size of the
      // number of derivatives. We add one to this for the value of the
      // function.
      const PHX::index_size_type hDim = extended_dimensions[0] + 1;
      return makeViewOfFieldRank<ScalarT,Layout,Device>(t,hDim);
    }
    else {
      return makeViewOfFieldRank<ScalarT,Layout,Device>(t);
    }
  }

}

#endif

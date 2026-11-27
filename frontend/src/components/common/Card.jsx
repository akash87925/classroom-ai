/**
 * Base surface card. `interactive` adds hover lift + emerald glow.
 */
export default function Card({
  children,
  className = '',
  interactive = false,
  glass = false,
  padded = true,
  as: Tag = 'div',
  ...props
}) {
  return (
    <Tag
      className={`${glass ? 'glass' : 'card'} ${padded ? 'p-5 sm:p-6' : ''} ${
        interactive
          ? 'transition-all duration-300 focus-card cursor-pointer'
          : ''
      } ${className}`}
      {...props}
    >
      {children}
    </Tag>
  )
}
